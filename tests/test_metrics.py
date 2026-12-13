import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from orchestra.data.repository import Repository
from orchestra.metrics import calculators as calc
from orchestra.metrics.decision import build_decision_metrics
from orchestra.schemas.request import load_requests

DATASET = Path(__file__).resolve().parents[1] / "dataset"


# ------------------------------------------------------------------ pure math
def test_rate_rounds_like_the_worked_samples():
    assert calc.rate_pct(1, 8) == 12.5
    assert calc.rate_pct(1, 32) == 3.12  # 3.125 -> sample answer says 3.12 (float round)
    assert calc.rate_pct(1, 3) == 33.33
    assert calc.rate_pct(None, 10) is None
    assert calc.rate_pct(3, 0) is None


def test_cost_per_outcome():
    assert calc.cost_per_outcome(72, 12) == 6.0
    assert calc.cost_per_outcome(51, 18) == 2.83
    assert calc.cost_per_outcome(51, 0) is None
    assert calc.cost_per_outcome(None, 5) is None


def test_net_value_matches_sample_and_incentive():
    assert calc.net_value(19, 58, 26) == 436.0  # case_12 worked answer
    assert calc.net_value(20, 40, 3.00, 0.55) == 9.0  # 20 x (3.00 - 0.55) - 40
    assert calc.net_value(19, None, 26) is None
    assert calc.net_value_per_dollar(436.0, 58) == 7.52


def test_project_outcomes_rounds_down():
    assert calc.project_outcomes(125, 20, 50) == 50
    assert calc.project_outcomes(125, 17, 58) == 36  # 36.63 -> 36
    assert calc.project_outcomes(125, 17, 0) is None


def test_meets_limit_is_exact_at_the_boundary():
    assert calc.meets_limit(6, 100, "<=", 6) is True  # exactly at the ceiling passes
    assert calc.meets_limit(7, 100, "<=", 6) is False
    assert calc.meets_limit(90, 100, ">=", 90) is True  # exactly at the floor passes
    assert calc.meets_limit(89, 100, ">=", 90) is False
    assert calc.meets_limit(1, 3, "<=", 33.33) is False  # 33.333...% > 33.33%
    assert calc.meets_limit(None, 25, "<=", 10) is None  # pending numerator
    assert calc.meets_limit(1, 0, "<=", 10) is None  # zero denominator


def test_limit_boundary_count():
    assert calc.limit_boundary_count(24, "<=", 6) == 1  # 1.44 late orders -> at most 1
    assert calc.limit_boundary_count(25, "<=", 8) == 2
    assert calc.limit_boundary_count(20, ">=", 90) == 18  # needs at least 18 of 20
    assert calc.limit_boundary_count(25, "<=", 4) == 1  # exactly 1.0 is allowed


def test_timing_vs_deadline():
    d = date(2026, 6, 7)
    assert calc.timing_vs_deadline("2026-06-08", d) == "after_deadline"
    assert calc.timing_vs_deadline("2026-06-07", d) == "before_deadline"
    assert calc.timing_vs_deadline(None, d) is None


# ------------------------------------------------ against the worked sample plans
@pytest.mark.skipif(not DATASET.exists(), reason="dataset/ not present")
def test_decision_metrics_match_all_sample_rows():
    repo = Repository(DATASET)
    out = pd.read_csv(DATASET / "sample_output.csv").set_index("case_id")
    checked = 0
    for req in load_requests(DATASET / "sample_marketing_requests.csv"):
        repo.set_case(req)
        mine = {
            (r.ad_variant_id, r.scope.scope_id): r
            for r in build_decision_metrics(req, repo.pooled_metrics())
        }
        for row in json.loads(out.loc[req.case_id, "decision_metrics_json"]):
            got = mine[(row["ad_variant_id"], row["scope"]["scope_id"])]
            ctx = f"{req.case_id} {row['ad_variant_id']} {row['scope']['scope_id']}"
            for side in ("primary", "secondary"):
                want, have = row[side], getattr(got, side)
                assert have.status == want["status"], ctx
                if want["value"] is None:
                    assert have.value is None, ctx
                else:
                    assert have.value == want["value"], ctx  # exact, no tolerance
            assert got.secondary.meets_limit == row["secondary"]["meets_limit"], ctx
            assert got.secondary.operator == row["secondary"]["operator"], ctx
            assert got.secondary.limit == row["secondary"]["limit"], ctx
            if "spend_usd" in row:
                assert got.spend_usd == pytest.approx(row["spend_usd"]), ctx
                assert got.qualifying_outcomes == row["qualifying_outcomes"], ctx
            checked += 1
    assert checked == 270
