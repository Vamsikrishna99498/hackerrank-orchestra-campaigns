import json
from pathlib import Path

import pandas as pd
import pytest

from orchestra.data.repository import Repository
from orchestra.metrics.allocate import AllocationConstraints, baseline_allocation
from orchestra.metrics.decision import build_case_metrics
from orchestra.schemas.output import (
    Allocation,
    CasePlan,
    Comparison,
    EvidenceRef,
    Scope,
    plan_to_row,
)
from orchestra.schemas.request import load_requests
from orchestra.verify import verify_plan

DATASET = Path(__file__).resolve().parents[1] / "dataset"
pytestmark = pytest.mark.skipif(not DATASET.exists(), reason="dataset/ not present")


@pytest.fixture(scope="module")
def repo() -> Repository:
    return Repository(DATASET)


@pytest.fixture(scope="module")
def reqs() -> dict:
    return {r.case_id: r for r in load_requests(DATASET / "sample_marketing_requests.csv")}


@pytest.fixture(scope="module")
def sample_rows() -> pd.DataFrame:
    return pd.read_csv(DATASET / "sample_output.csv").set_index("case_id")


def sample_plan(sample_rows, case_id: str) -> CasePlan:
    r = sample_rows.loc[case_id]
    return CasePlan(
        allocations=json.loads(r.allocations_json),
        unallocated_budget_usd=float(r.unallocated_budget_usd),
        decision_metrics=json.loads(r.decision_metrics_json),
        creative_recommendations=json.loads(r.creative_recommendations_json),
        comparisons=json.loads(r.comparisons_json),
        evidence_refs=json.loads(r.evidence_refs_json),
        rationale=r.rationale,
    )


# ---------------------------------------------------- calibration on the samples
def test_baseline_allocator_reproduces_every_sample_allocation(repo, reqs, sample_rows):
    for cid, req in reqs.items():
        repo.set_case(req)
        got = baseline_allocation(req, build_case_metrics(req, repo), repo.slots())
        want = sample_plan(sample_rows, cid).allocations
        key = lambda a: (a.scope.scope_id, a.ad_variant_id)  # noqa: E731
        assert {key(a): a.allocation_usd for a in got} == {
            key(a): a.allocation_usd for a in want
        }, cid


def test_verifier_passes_every_worked_sample_plan(repo, reqs, sample_rows):
    for cid, req in reqs.items():
        violations = verify_plan(req, sample_plan(sample_rows, cid), repo)
        assert violations == [], (cid, violations)


# ------------------------------------------------- broken plans must be caught
def codes(repo, req, plan, **kw) -> set[str]:
    return {v.code for v in verify_plan(req, plan, repo, **kw)}


@pytest.fixture
def case01(repo, reqs, sample_rows):
    return reqs["case_01"], sample_plan(sample_rows, "case_01")


def test_catches_budget_errors(repo, case01):
    req, plan = case01
    assert "BUDGET_SUM" in codes(repo, req, plan.model_copy(update={"unallocated_budget_usd": 0}))
    plan.allocations[1] = Allocation(
        ad_variant_id="ad_13", scope=Scope(scope_id="scope_29"), allocation_usd=500
    )
    found = codes(repo, req, plan.model_copy(update={"unallocated_budget_usd": -320}))
    assert {"OVER_BUDGET", "UNALLOCATED_NEGATIVE", "SCOPE_CAP"} <= found


def test_catches_ad_limit_and_scope_total(repo, case01):
    req, plan = case01
    over_limit = plan.model_copy(deep=True)
    over_limit.allocations[0].allocation_usd = 60  # Boston text ad limit is $55
    over_limit.unallocated_budget_usd = 10
    assert "AD_LIMIT" in codes(repo, req, over_limit)


def test_catches_funding_on_a_pending_or_failed_limit(repo, case01):
    req, plan = case01
    failed = plan.model_copy(deep=True)  # Boston video: 12% uninstalls, limit 10%
    failed.allocations[0] = Allocation(
        ad_variant_id="ad_13", scope=Scope(scope_id="scope_110"), allocation_usd=55
    )
    assert "LIMIT_NOT_MET" in codes(repo, req, failed)
    pending = plan.model_copy(deep=True)  # Seattle text: uninstall report still pending
    pending.allocations[1] = Allocation(
        ad_variant_id="ad_12", scope=Scope(scope_id="scope_29"), allocation_usd=110
    )
    assert "LIMIT_NOT_MET" in codes(repo, req, pending)


def test_catches_unknown_slot_duplicates_and_min_outcomes(repo, case01):
    req, plan = case01
    ghost = plan.model_copy(deep=True)
    ghost.allocations[0] = Allocation(
        ad_variant_id="ad_999", scope=Scope(scope_id="scope_110"), allocation_usd=55
    )
    assert "UNKNOWN_SLOT" in codes(repo, req, ghost)
    dup = plan.model_copy(deep=True)
    dup.allocations.append(dup.allocations[0].model_copy())
    assert "DUPLICATE_SLOT" in codes(repo, req, dup)
    assert "MIN_OUTCOMES" in codes(repo, req, plan, min_confirmed_outcomes=100)


def test_catches_ineligible_scope(repo, reqs):
    for req in reqs.values():
        repo.set_case(req)
        bad = [s for s in repo.slots() if s["eligible"] == 0]
        if bad:
            plan = CasePlan(
                allocations=[
                    Allocation(
                        ad_variant_id=bad[0]["ad_id"],
                        scope=Scope(scope_id=bad[0]["scope_id"]),
                        allocation_usd=10,
                    )
                ],
                unallocated_budget_usd=req.budget_usd - 10,
                decision_metrics=build_case_metrics(req, repo),
                evidence_refs=[EvidenceRef(source_id=req.case_id, detail="x")],
                rationale="x",
            )
            assert "INELIGIBLE_SCOPE" in codes(repo, req, plan)
            return
    pytest.fail("no ineligible slot found in the samples")


def test_catches_bad_citations_and_tampered_metrics(repo, case01):
    req, plan = case01
    plan = plan.model_copy(deep=True)
    plan.evidence_refs += [
        EvidenceRef(source_id="outcome-report_99999", detail="made up"),
        EvidenceRef(source_id="case_02", detail="another case"),
        EvidenceRef(source_id="mystery_7", detail="?"),
    ]
    plan.decision_metrics[0].secondary.meets_limit = True
    found = codes(repo, req, plan)
    assert {"EVIDENCE_UNKNOWN", "EVIDENCE_OUT_OF_SCOPE", "EVIDENCE_UNSUPPORTED"} <= found
    assert "METRICS_MISMATCH" in found


def test_catches_incomplete_test_designs(repo, case01):
    req, plan = case01
    plan = plan.model_copy(deep=True)
    plan.comparisons = [Comparison(status="proposed", arms=["a", "b"], varied=["x"], held_fixed=[])]
    assert "TEST_NO_DECISION_RULE" in codes(repo, req, plan)


# ------------------------------------------------------------ source_status
def test_source_status_after_cutoff(repo):
    scored = load_requests(DATASET / "marketing_requests.csv")  # the samples have none
    for req in scored:
        repo.set_case(req)
        row = repo._con.execute(
            """SELECT o.report_id FROM outcome_reports_db.outcome_reports o, ctx
               WHERE o.reported_on > ctx.as_of
                 AND o.delivery_id IN (
                       SELECT delivery_id FROM v_delivery WHERE case_id = ctx.case_id)
               LIMIT 1"""
        ).fetchone()
        if row:
            assert repo.source_status(row[0]) == "after_cutoff"
            return
    pytest.fail("no post-cutoff outcome report found in the scored requests")


def test_source_status_basics(repo, reqs):
    repo.set_case(reqs["case_01"])
    assert repo.source_status("case_01") == "ok"
    assert repo.source_status("case_02") == "out_of_scope"
    assert repo.source_status("scope_110") == "ok"
    assert repo.source_status("delivery_01") == "ok"
    assert repo.source_status("delivery_99999") == "unknown"
    assert repo.source_status("ad-limit_01") == "ok"
    assert repo.source_status("ab-test_01") == "ok"
    assert repo.source_status("nonsense") == "unsupported"


# ------------------------------------------------------------- CSV row writer
def test_plan_to_row_formats_like_the_samples(repo, reqs, sample_rows):
    row = plan_to_row("case_01", sample_plan(sample_rows, "case_01"))
    assert list(row) == [
        "case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
        "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale",
    ]  # fmt: skip
    assert json.loads(row["allocations_json"]) == [
        {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 55},
        {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_29"}, "allocation_usd": 110},
    ]
    assert row["unallocated_budget_usd"] == 15
    metrics = json.loads(row["decision_metrics_json"])
    pending = next(m for m in metrics if m["secondary"]["status"] == "pending")
    assert pending["secondary"]["value"] is None and pending["secondary"]["meets_limit"] is None
    proposed = [c for c in json.loads(row["comparisons_json"]) if c["status"] == "proposed"][0]
    assert proposed["comparison_id"] is None  # a proposed test keeps its explicit null id


def test_empty_plan_row_uses_empty_arrays():
    plan = CasePlan(
        allocations=[], unallocated_budget_usd=200, decision_metrics=[], rationale="Hold."
    )
    row = plan_to_row("case_x", plan)
    assert row["allocations_json"] == "[]" and row["creative_recommendations_json"] == "[]"
    assert row["unallocated_budget_usd"] == 200


def test_constraints_change_the_reference_allocation(repo, reqs):
    req = reqs["case_01"]
    repo.set_case(req)
    metrics, slots = build_case_metrics(req, repo), repo.slots()
    one = baseline_allocation(req, metrics, slots, AllocationConstraints(max_placements=1))
    assert len(one) == 1
    none = baseline_allocation(
        req, metrics, slots, AllocationConstraints(min_confirmed_outcomes=999)
    )
    assert none == []


def test_catches_leaked_self_talk_in_written_text(repo, case01):
    req, plan = case01
    plan = plan.model_copy(deep=True)
    plan.rationale = "Fund ad_12. Both pass? Wait, the video fails the limit."
    assert "TEXT_ARTIFACT" in codes(repo, req, plan)
    plan.rationale = "Fund ad_12 and ad_13; the Boston video misses the uninstall limit."
    assert "TEXT_ARTIFACT" not in codes(repo, req, plan)


def test_catches_runaway_rationale(repo, case01):
    req, plan = case01
    plan = plan.model_copy(deep=True)
    plan.rationale = "Fund ad_12 and ad_13 because both pass the limit. " * 200
    assert "RATIONALE_TOO_LONG" in codes(repo, req, plan)
    plan.rationale = "Fund ad_12 and ad_13; the Boston video misses the uninstall limit."
    assert "RATIONALE_TOO_LONG" not in codes(repo, req, plan)
