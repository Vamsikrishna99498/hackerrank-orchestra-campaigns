import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from orchestra.data.repository import Repository
from orchestra.graph.interpret import build_messages, interpret_case, sanitize_card
from orchestra.graph.judge import find_ambiguities, judge_evidence
from orchestra.llm.client import LLMClient
from orchestra.llm.fake import FakeBackend
from orchestra.metrics.allocate import AllocationConstraints, SharedCap, baseline_allocation
from orchestra.metrics.decision import build_case_metrics
from orchestra.schemas.case_card import AdValue, Ask, CaseCard, SharedCapTerm
from orchestra.schemas.judge import JudgeVerdict, ReportChoice
from orchestra.schemas.output import CasePlan
from orchestra.schemas.request import load_requests
from orchestra.verify import verify_plan

DATASET = Path(__file__).resolve().parents[1] / "dataset"
pytestmark = pytest.mark.skipif(not DATASET.exists(), reason="dataset/ not present")


@pytest.fixture(scope="module")
def repo() -> Repository:
    return Repository(DATASET)


@pytest.fixture(scope="module")
def scored() -> dict:
    return {r.case_id: r for r in load_requests(DATASET / "marketing_requests.csv")}


@pytest.fixture(scope="module")
def samples() -> dict:
    return {r.case_id: r for r in load_requests(DATASET / "sample_marketing_requests.csv")}


def llm(*responses) -> tuple[LLMClient, FakeBackend]:
    backend = FakeBackend(list(responses))
    return LLMClient(backend, requests_per_minute=0, sleep=lambda s: None), backend


# --------------------------------------------------------------- N2 interpret
def test_interpret_prompt_fences_untrusted_text_and_lists_valid_ids(repo, scored):
    req = scored["case_401"]
    user = build_messages(req, repo)[1]["content"]
    assert f'<untrusted source="{req.case_id}.question">' in user
    assert "ad_46" in user and "scope_id | region" in user
    assert req.question in user


def test_sanitize_drops_ids_outside_the_case(repo, scored):
    repo.set_case(scored["case_401"])
    card = CaseCard(
        asks=[Ask(kind="allocate", detail="x")],
        reservation_order_scope_ids=["scope_nowhere"],
        exclude_ads=["ad_999", "ad_46"],
        reference_delivery_id="delivery_99999",
        shared_caps=[SharedCapTerm(ad_ids=["ad_46", "ad_000"], cap_usd=120)],
    )
    clean, notes = sanitize_card(card, repo)
    assert clean.reservation_order_scope_ids == [] and clean.exclude_ads == ["ad_46"]
    assert clean.reference_delivery_id is None and clean.shared_caps[0].ad_ids == ["ad_46"]
    assert len(notes) >= 3


def test_dated_terms_resolve_to_the_one_in_effect(repo):
    card = CaseCard(
        asks=[],
        shared_caps=[
            SharedCapTerm(ad_ids=["ad_46", "ad_47"], cap_usd=128, effective_on="2026-08-12"),
            SharedCapTerm(ad_ids=["ad_47", "ad_46"], cap_usd=120, effective_on="2026-08-18"),
            SharedCapTerm(ad_ids=["ad_46", "ad_47"], cap_usd=150, effective_on="2026-08-25"),
        ],
        ad_values=[
            AdValue(ad_id="ad_09", value_usd=22, effective_on="2026-12-15"),
            AdValue(ad_id="ad_09", value_usd=30, effective_on="2026-12-20"),
            AdValue(ad_id="ad_11", value_usd=25),
        ],
    )
    caps = card.resolved_shared_caps(date(2026, 8, 19))
    assert [(c.ad_ids, c.cap_usd) for c in caps] == [(["ad_46", "ad_47"], 120)]
    assert card.resolved_ad_values(date(2026, 12, 16)) == {"ad_09": 22, "ad_11": 25}


def test_interpret_case_makes_one_call_and_returns_a_clean_card(repo, scored):
    card = CaseCard(
        asks=[Ask(kind="allocate", detail="split the budget")], min_confirmed_outcomes=9
    )
    client, backend = llm(card)
    got, notes = interpret_case(client, scored["case_422"], repo)
    assert len(backend.calls) == 1 and got.min_confirmed_outcomes == 9 and notes == []
    assert got.to_constraints(date(2026, 1, 27)).min_confirmed_outcomes == 9


# ----------------------------------------------------------------- N4 judge
def test_exactly_the_cases_with_something_to_judge_are_flagged(repo, scored):
    own = sum(bool(find_ambiguities(repo, r)) for r in scored.values())
    with_peers = sum(bool(find_ambiguities(repo, r, include_peers=True)) for r in scored.values())
    assert own == 118  # the client's own deliveries
    assert with_peers == 143  # plus peer-brand benchmark rows (only used for benchmark asks)


def test_clean_cases_skip_the_model_entirely(repo, scored):
    clean = next(r for r in scored.values() if not find_ambiguities(repo, r))
    client, backend = llm(JudgeVerdict(choices=[]))
    result = judge_evidence(client, clean, repo)
    assert result.skipped and backend.calls == []


def _slot_outcomes(repo, delivery_id):
    d = next(x for x in repo.delivery_metrics() if x["delivery_id"] == delivery_id)
    return d["outcome_count"], d["outcome_status"]


def test_judge_can_pin_an_earlier_signed_snapshot(repo, scored):
    req = scored["case_54"]  # unlabeled 228, then "signed review replacing the cumulative snapshot"
    amb = next(a for a in find_ambiguities(repo, req) if a.delivery_id == "delivery_825")
    assert _slot_outcomes(repo, "delivery_825") == (108, "confirmed")  # default: latest confirmed
    first = amb.snapshots[0]["report_id"]
    verdict = JudgeVerdict(
        choices=[ReportChoice(delivery_id="delivery_825", event=req.success_event,
                              chosen_report_id=first, usable=True, reason="test")]
    )  # fmt: skip
    result = judge_evidence(llm(verdict)[0], req, repo)
    assert [c.delivery_id for c in result.applied] == ["delivery_825"] and result.rejected == []
    assert _slot_outcomes(repo, "delivery_825") == (228, "confirmed")


def test_judge_can_mark_a_delivery_unusable(repo, scored):
    req = scored["case_43"]
    amb = find_ambiguities(repo, req)[0]
    verdict = JudgeVerdict(
        choices=[ReportChoice(delivery_id=amb.delivery_id, event=req.success_event,
                              chosen_report_id=None, usable=False, reason="placeholder")]
    )  # fmt: skip
    judge_evidence(llm(verdict)[0], req, repo)
    count, status = _slot_outcomes(repo, amb.delivery_id)
    assert status == "unavailable" or status == "excluded"  # per-delivery label; never confirmed
    pooled = next(p for p in repo.pooled_metrics() if amb.delivery_id in p["delivery_ids"])
    assert pooled["n_outcome_confirmed"] < pooled["n_deliveries"]


def test_judge_rejects_invented_ids_and_set_case_clears_choices(repo, scored):
    req = scored["case_54"]
    verdict = JudgeVerdict(
        choices=[
            ReportChoice(delivery_id="delivery_825", event=req.success_event,
                         chosen_report_id="outcome-report_99999", usable=True, reason="x"),
            ReportChoice(delivery_id="delivery_1", event=req.success_event,
                         chosen_report_id=None, usable=False, reason="x"),
        ]
    )  # fmt: skip
    result = judge_evidence(llm(verdict)[0], req, repo)
    assert result.applied == [] and len(result.rejected) == 2
    assert _slot_outcomes(repo, "delivery_825") == (108, "confirmed")  # unchanged
    pin = ReportChoice(delivery_id="delivery_825", event=req.success_event,
                       chosen_report_id=find_ambiguities(repo, req)[0].snapshots[0]["report_id"],
                       usable=True, reason="x")  # fmt: skip
    repo.set_outcome_choices([pin])
    repo.set_case(req)  # a new case must not inherit the previous case's choices
    assert _slot_outcomes(repo, "delivery_825") == (108, "confirmed")


# -------------------------------------------------- constraints in the allocator
@pytest.fixture
def case01(repo, samples):
    req = samples["case_01"]
    repo.set_case(req)
    return req, build_case_metrics(req, repo), repo.slots()


def amounts(allocs):
    return [(a.ad_variant_id, a.scope.scope_id, a.allocation_usd) for a in allocs]


def test_shared_cap_limits_two_ads_together(case01):
    req, metrics, slots = case01
    c = AllocationConstraints(shared_caps=[SharedCap(ad_ids=["ad_12", "ad_13"], cap_usd=100)])
    assert amounts(baseline_allocation(req, metrics, slots, c)) == [("ad_13", "scope_29", 100)]


def test_exclusion_and_reservation_order(case01):
    req, metrics, slots = case01
    ex = AllocationConstraints(exclude_ads=["ad_13"])
    assert amounts(baseline_allocation(req, metrics, slots, ex)) == [("ad_12", "scope_110", 55)]
    first = AllocationConstraints(priority_scopes=["scope_110"])
    assert [a[0] for a in amounts(baseline_allocation(req, metrics, slots, first))] == [
        "ad_12",
        "ad_13",
    ]


def test_verifier_enforces_the_same_constraints(repo, samples, case01):
    req, _, _ = case01
    row = pd.read_csv(DATASET / "sample_output.csv").set_index("case_id").loc["case_01"]
    plan = CasePlan(
        allocations=json.loads(row.allocations_json),
        unallocated_budget_usd=float(row.unallocated_budget_usd),
        decision_metrics=json.loads(row.decision_metrics_json),
        evidence_refs=json.loads(row.evidence_refs_json),
        rationale=row.rationale,
    )
    con = AllocationConstraints(
        max_placements=1, exclude_ads=["ad_12"],
        shared_caps=[SharedCap(ad_ids=["ad_12", "ad_13"], cap_usd=100)],
    )  # fmt: skip
    found = {v.code for v in verify_plan(req, plan, repo, constraints=con)}
    assert {"TOO_MANY_PLACEMENTS", "EXCLUDED_AD", "SHARED_CAP"} <= found
