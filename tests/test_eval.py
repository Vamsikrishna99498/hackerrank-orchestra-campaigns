import json
from pathlib import Path

import pandas as pd
import pytest

from orchestra.creative.store import CreativeStore
from orchestra.data.repository import Repository
from orchestra.eval.calibrate import calibrate
from orchestra.eval.checks import evaluate_row
from orchestra.eval.report import write_evaluation_md, write_usage_report
from orchestra.llm.usage import UsageRecord
from orchestra.schemas.request import load_requests

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"
pytestmark = pytest.mark.skipif(not DATASET.exists(), reason="dataset/ not present")


@pytest.fixture(scope="module")
def repo() -> Repository:
    return Repository(DATASET)


@pytest.fixture(scope="module")
def reqs() -> dict:
    return {r.case_id: r for r in load_requests(DATASET / "sample_marketing_requests.csv")}


@pytest.fixture(scope="module")
def answers() -> pd.DataFrame:
    return pd.read_csv(DATASET / "sample_output.csv").set_index("case_id")


def row_of(answers, cid) -> dict:
    r = answers.loc[cid].to_dict()
    r["case_id"] = cid
    r["unallocated_budget_usd"] = str(r["unallocated_budget_usd"])
    return r


def test_the_worked_sample_answers_do_not_fail_the_evaluator(repo, reqs, answers):
    """Calibration of the evaluator itself: ground-truth plans must not be marked FAIL."""
    store = CreativeStore(ROOT / "artifacts/creative")
    failures = {}
    for cid, req in reqs.items():
        ev = evaluate_row(req, row_of(answers, cid), repo, store=store)
        if ev.verdict == "FAIL":
            failures[cid] = [(c.id, c.detail[:120]) for c in ev.failed()]
    assert failures == {}


def test_broken_rows_fail_in_the_right_dimension(repo, reqs, answers):
    req = reqs["case_01"]
    good = row_of(answers, "case_01")

    over = dict(good, unallocated_budget_usd="0")  # no longer adds up to the budget
    ev = evaluate_row(req, over, repo)
    assert ev.verdict == "FAIL" and [c.id for c in ev.failed("decision")] == [
        "D1_budget_arithmetic"
    ]

    funded = json.loads(good["allocations_json"])
    funded[0]["ad_variant_id"] = "ad_13"  # Boston video: 12% uninstalls, over the limit
    ev = evaluate_row(req, dict(good, allocations_json=json.dumps(funded)), repo)
    assert "D3_limits_and_confirmation" in {c.id for c in ev.failed("decision")}

    refs = json.loads(good["evidence_refs_json"]) + [
        {"source_id": "outcome-report_99999", "detail": "x"}
    ]
    ev = evaluate_row(req, dict(good, evidence_refs_json=json.dumps(refs)), repo)
    assert "E2_sources_valid_and_visible" in {c.id for c in ev.failed("evidence")}

    ev = evaluate_row(req, dict(good, rationale="Fund both? Wait, no."), repo)
    assert "R5_clean_text" in {c.id for c in ev.failed("reasoning")}

    assert evaluate_row(req, dict(good, allocations_json="not json"), repo).verdict == "FAIL"


def test_recomputed_metrics_must_match(repo, reqs, answers):
    req = reqs["case_01"]
    good = row_of(answers, "case_01")
    metrics = json.loads(good["decision_metrics_json"])
    metrics[0]["primary"]["value"] = 1.0
    ev = evaluate_row(req, dict(good, decision_metrics_json=json.dumps(metrics)), repo)
    assert "R1_metrics_recomputed" in {c.id for c in ev.failed("reasoning")}


def test_fabricated_comparison_arms_and_creative_timestamps_are_caught(repo, reqs, answers):
    req = reqs["case_01"]
    good = row_of(answers, "case_01")
    cmp = json.loads(good["comparisons_json"])
    cmp[0]["arms"] = ["arm_07", "arm_08"]
    ev = evaluate_row(req, dict(good, comparisons_json=json.dumps(cmp)), repo)
    assert "R2_comparisons_grounded" in {c.id for c in ev.failed("reasoning")}

    recs = json.loads(good["creative_recommendations_json"])
    recs[0]["reference"] = "05:00–05:30"  # the video is 10 s long
    store = CreativeStore(ROOT / "artifacts/creative")
    ev = evaluate_row(
        req, dict(good, creative_recommendations_json=json.dumps(recs)), repo, store=store
    )
    assert "R4_creative_claims_grounded" in {c.id for c in ev.failed("reasoning", "warning")}


def test_calibration_scores_a_row_against_its_own_answer(answers):
    row = row_of(answers, "case_01")
    score = calibrate(row, row)
    assert score["alloc_exact"] and score["unallocated_equal"] and score["evidence_recall"] == 1.0
    assert score["metrics_rows_equal"] == score["metrics_rows_total"]


def test_reports_are_written(repo, reqs, answers, tmp_path):
    ev = evaluate_row(reqs["case_01"], row_of(answers, "case_01"), repo)
    write_evaluation_md([ev], tmp_path / "e.md", title="T", missing=["case_99"])
    text = (tmp_path / "e.md").read_text()
    assert "| case_01 |" in text and "Not yet run: case_99" in text

    recs = [
        UsageRecord(label="x", model="m", input_tokens=1000, output_tokens=200, case_id="c1"),
        UsageRecord(
            label="x", model="m", input_tokens=1000, output_tokens=200, cached=True, case_id="c2"
        ),
    ]
    write_usage_report([("Run", recs, 2)], tmp_path / "u.md", prices={"m": (0.10, 0.40)})
    u = (tmp_path / "u.md").read_text()
    assert (
        "2,000" in u and "Average tokens | 1,200" in u and "0.0004" in u
    )  # (2000x0.10 + 400x0.40)/1e6
