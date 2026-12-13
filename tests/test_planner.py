import json
from datetime import date
from pathlib import Path

import pytest

from orchestra.creative.store import CreativeStore
from orchestra.data.repository import Repository
from orchestra.graph.judge import find_ambiguities, judge_evidence
from orchestra.graph.plan import (
    PlannedAllocation,
    PlannedComparison,
    PlannedEvidence,
    PlannedRecommendation,
    PlannerOutput,
    build_context,
    plan_case,
)
from orchestra.graph.plan_support import Deviation, days_to_settle
from orchestra.llm.client import LLMClient
from orchestra.llm.fake import FakeBackend
from orchestra.metrics.allocate import baseline_allocation
from orchestra.metrics.decision import build_case_metrics
from orchestra.schemas.case_card import Ask, CaseCard, TestRequest
from orchestra.schemas.judge import JudgeVerdict, ReportChoice
from orchestra.schemas.output import plan_to_row
from orchestra.schemas.request import load_requests
from orchestra.verify import verify_plan

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"
pytestmark = pytest.mark.skipif(not DATASET.exists(), reason="dataset/ not present")


@pytest.fixture(scope="module")
def repo() -> Repository:
    return Repository(DATASET)


@pytest.fixture(scope="module")
def samples() -> dict:
    return {r.case_id: r for r in load_requests(DATASET / "sample_marketing_requests.csv")}


@pytest.fixture(scope="module")
def scored() -> dict:
    return {r.case_id: r for r in load_requests(DATASET / "marketing_requests.csv")}


def client(*responses) -> tuple[LLMClient, FakeBackend]:
    backend = FakeBackend(list(responses))
    return LLMClient(backend, requests_per_minute=0, sleep=lambda s: None), backend


def good(**over) -> PlannerOutput:
    base = dict(
        allocations=[
            PlannedAllocation(ad_variant_id="ad_12", scope_id="scope_110", allocation_usd=55),
            PlannedAllocation(ad_variant_id="ad_13", scope_id="scope_29", allocation_usd=110),
        ],
        rationale="Use Boston text and Seattle video; the Boston video misses the 10% limit.",
    )
    return PlannerOutput(**{**base, **over})


CARD = CaseCard(asks=[Ask(kind="allocate", detail="split $180")])


# ------------------------------------------------------------------- context
def test_context_has_the_code_computed_tables_and_fences_untrusted_text(repo, samples):
    req = samples["case_01"]
    repo.set_case(req)
    metrics = build_case_metrics(req, repo)
    base = baseline_allocation(req, metrics, repo.slots())
    ctx = build_context(req, CARD, repo, metrics, base, None)
    assert "REFERENCE ALLOCATION" in ctx and "ad_12 @ scope_110: $55" in ctx
    assert "meets_limit=False" in ctx and "meets_limit=None" in ctx  # failed and pending slots
    assert "(after_deadline)" in ctx or "(before_deadline)" in ctx  # pending result timing
    assert '<untrusted source="case_01.question">' in ctx
    assert "CREATIVES" not in ctx  # only when the card flags it


def test_creative_descriptions_appear_only_when_flagged(repo, samples):
    req = samples["case_01"]
    repo.set_case(req)
    metrics = build_case_metrics(req, repo)
    base = baseline_allocation(req, metrics, repo.slots())
    card = CaseCard(asks=[], needs_creative_inspection=True, creative_focus_ad_ids=["ad_13"])
    ctx = build_context(req, card, repo, metrics, base, CreativeStore(ROOT / "artifacts/creative"))
    assert "CREATIVES" in ctx and "Order ahead" in ctx and "segment video-segment_" in ctx


# --------------------------------------------------------------------- happy path
def test_a_good_plan_passes_verification_in_one_call(repo, samples):
    req = samples["case_01"]
    out = good(
        creative_recommendations=[
            PlannedRecommendation(
                ad_variant_id="ad_13", element="video opening", reference="00:03–00:04",
                proposed_change="Open with the phone shot", reason="peak CTA window",
                source_id="video-segment_02",
            )
        ],
        evidence_refs=[PlannedEvidence(source_id="video-segment_02", detail="phone shot at 00:03")],
    )  # fmt: skip
    c, backend = client(out)
    result = plan_case(c, req, CARD, repo)
    assert len(backend.calls) == 1 and result.attempts == 1 and not result.fallback
    assert result.violations == [] and result.plan.unallocated_budget_usd == 15
    refs = {r.source_id: r.detail for r in result.plan.evidence_refs}
    assert "8 qualifying outcomes" in refs["outcome-report_04"]  # written by code, so accurate
    assert refs["video-segment_02"] == "phone shot at 00:03"  # the model's extra citation
    assert len(result.plan.decision_metrics) == 4  # the code-computed table, not the model's


# ---------------------------------------------------------------- retry / fallback
def test_a_violation_is_sent_back_and_fixed(repo, samples):
    req = samples["case_01"]
    bad = good(
        allocations=[
            PlannedAllocation(ad_variant_id="ad_12", scope_id="scope_29", allocation_usd=110)
        ]  # Seattle text: secondary pending
    )
    c, backend = client(bad, good())
    result = plan_case(c, req, CARD, repo)
    assert result.attempts == 2 and not result.fallback and result.violations == []
    retry_prompt = backend.calls[1]["messages"][-1]["content"]
    assert "LIMIT_NOT_MET" in retry_prompt and "DEVIATION" not in result.plan.rationale


def test_persistent_violations_fall_back_to_the_reference_rule(repo, samples):
    req = samples["case_01"]
    bad = good(
        allocations=[
            PlannedAllocation(ad_variant_id="ad_13", scope_id="scope_110", allocation_usd=55)
        ]  # Boston video: 12% uninstalls
    )
    c, backend = client(bad)
    result = plan_case(c, req, CARD, repo)
    assert result.fallback and result.attempts == 3 and len(backend.calls) == 3
    assert {a.ad_variant_id for a in result.plan.allocations} == {"ad_12", "ad_13"}
    assert verify_plan(req, result.plan, repo) == []  # the fallback itself is valid
    assert "not completed" in result.plan.rationale


# ------------------------------------------------------------------- deviations
def test_deviation_needs_a_rule_in_the_request_and_must_be_named(repo, samples):
    req = samples["case_01"]
    lower = good(
        allocations=[
            PlannedAllocation(ad_variant_id="ad_12", scope_id="scope_110", allocation_usd=40),
            PlannedAllocation(ad_variant_id="ad_13", scope_id="scope_29", allocation_usd=110),
        ]
    )
    # no rule in the request: any deviation is rejected, so the loop falls back
    assert plan_case(client(lower)[0], req, CARD, repo).fallback
    # a stated rule, but the model did not name it: rejected
    card = CaseCard(asks=[], other_rules=["keep Boston text at or below $40"])
    assert plan_case(client(lower)[0], req, card, repo).fallback
    # a stated rule, named in deviations: accepted
    named = lower.model_copy(
        update={
            "deviations": [
                Deviation(
                    ad_variant_id="ad_12", scope_id="scope_110",
                    constraint="keep Boston text at or below $40",
                )
            ]
        }
    )  # fmt: skip
    result = plan_case(client(named)[0], req, card, repo)
    assert not result.fallback and result.plan.unallocated_budget_usd == 30


# --------------------------------------------------------------- test arithmetic
def test_test_cost_budget_and_timing_are_computed_by_code(repo, samples):
    req = samples["case_01"]
    repo.set_case(req)
    assert days_to_settle(repo) == 8  # delivery to settled secondary in this campaign
    proposed = PlannedComparison(
        status="proposed", arms=["current opening", "order ahead first"],
        varied=["opening scene"], held_fixed=["copy"], decision_rule="switch if cheaper and <=10%",
    )  # fmt: skip
    base = dict(per_arm_media_usd=25, one_time_fee_usd=6)
    late = CaseCard(
        asks=[], test=TestRequest(requested=True, result_needed_by="2026-06-10", **base)
    )
    result = plan_case(client(good(comparisons=[proposed]))[0], req, late, repo)
    cmp = result.plan.comparisons[0]
    assert (cmp.estimated_cost_usd, cmp.available_for_test_usd) == (56, 15)
    assert cmp.fits_budget is False and cmp.fits_deadline is False  # ready 2026-06-13 > 06-10
    assert cmp.model_extra["estimated_ready_on"] == "2026-06-13"
    on_time = CaseCard(
        asks=[], test=TestRequest(requested=True, result_needed_by="2026-06-20", **base)
    )
    result = plan_case(client(good(comparisons=[proposed]))[0], req, on_time, repo)
    assert result.plan.comparisons[0].fits_deadline is True
    row = plan_to_row("case_01", result.plan)
    assert json.loads(row["comparisons_json"])[0]["estimated_ready_on"] == "2026-06-13"


def test_model_cannot_overwrite_test_arithmetic(repo, samples):
    req = samples["case_01"]
    sneaky = PlannedComparison(
        status="proposed", arms=["a", "b"], varied=["x"], held_fixed=["y"], decision_rule="r"
    )
    card = CaseCard(asks=[], test=TestRequest(requested=True, per_arm_media_usd=5))
    result = plan_case(client(good(comparisons=[sneaky]))[0], req, card, repo)
    assert result.plan.comparisons[0].estimated_cost_usd == 10  # 2 arms x $5


# -------------------------------------------------- judge choices survive the loop
def test_verification_keeps_the_judges_pinned_snapshot(repo, scored):
    req = scored["case_54"]
    amb = next(a for a in find_ambiguities(repo, req) if a.delivery_id == "delivery_825")
    pin = ReportChoice(
        delivery_id="delivery_825", event=req.success_event,
        chosen_report_id=amb.snapshots[0]["report_id"], usable=True, reason="x",
    )  # fmt: skip
    judge_evidence(client(JudgeVerdict(choices=[pin]))[0], req, repo)
    before = next(d for d in repo.delivery_metrics() if d["delivery_id"] == "delivery_825")
    assert before["outcome_count"] == 228
    empty = plan_case(
        client(PlannerOutput(allocations=[], rationale="Hold."))[0], req, CaseCard(asks=[]), repo
    )
    after = next(d for d in repo.delivery_metrics() if d["delivery_id"] == "delivery_825")
    assert after["outcome_count"] == 228  # verify_plan did not reset the case
    assert empty.plan is not None
    repo.set_case(req)  # leave the shared repo clean
    assert date(2026, 1, 1) < req.as_of
