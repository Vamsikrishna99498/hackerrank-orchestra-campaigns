from pathlib import Path

import pytest

from orchestra.data.repository import Repository
from orchestra.schemas.request import load_requests

DATASET = Path(__file__).resolve().parents[1] / "dataset"
pytestmark = pytest.mark.skipif(not DATASET.exists(), reason="dataset/ not present")


@pytest.fixture(scope="module")
def repo() -> Repository:
    return Repository(DATASET)


@pytest.fixture(scope="module")
def requests() -> dict:
    rows = load_requests(DATASET / "marketing_requests.csv")
    rows += load_requests(DATASET / "sample_marketing_requests.csv")
    return {r.case_id: r for r in rows}


def by(rows: list[dict], key: str) -> dict:
    return {r[key]: r for r in rows}


def test_case_01_delivery_metrics(repo, requests):
    repo.set_case(requests["case_01"])
    m = by(repo.delivery_metrics(), "delivery_id")
    assert {k: m[k]["outcome_count"] for k in m} == {
        "delivery_01": 12,
        "delivery_02": 8,
        "delivery_03": 15,
        "delivery_04": 9,
    }
    assert [m[k]["cost_per_outcome"] for k in sorted(m)] == [6.0, 9.0, 6.0, 10.0]
    assert m["delivery_01"]["secondary_rate_pct"] == 12.0  # 3 of 25, over the 10% limit
    assert m["delivery_02"]["secondary_rate_pct"] == 4.0
    assert m["delivery_03"]["secondary_rate_pct"] == pytest.approx(3.33, abs=0.01)
    # Seattle text uninstall report settles after the cutoff, so it is pending, with no rate
    assert m["delivery_04"]["secondary_status"] == "pending"
    assert m["delivery_04"]["secondary_rate_pct"] is None


def test_case_01_caps(repo, requests):
    repo.set_case(requests["case_01"])
    slots = {(s["scope_id"], s["ad_id"]): s for s in repo.slots()}
    assert slots[("scope_110", "ad_12")]["effective_cap_usd"] == 55  # ad limit below scope cap
    assert slots[("scope_29", "ad_13")]["effective_cap_usd"] == 110  # scope cap


def test_pooled_equals_sum_of_deliveries(repo, requests):
    pooled_checked = 0
    for case in requests.values():
        repo.set_case(case)
        rows = repo.delivery_metrics()
        for p in repo.pooled_metrics():
            mine = [r for r in rows if (r["scope_id"], r["ad_id"]) == (p["scope_id"], p["ad_id"])]
            assert p["n_deliveries"] == len(mine)
            assert p["spend_usd"] == pytest.approx(sum(r["spend_usd"] for r in mine))
            conf = [r["outcome_count"] for r in mine if r["outcome_status"] == "confirmed"]
            assert (p["outcomes"] or 0) == pytest.approx(sum(conf))
            pooled_checked += p["n_deliveries"] > 1
    assert pooled_checked > 0  # the dataset does contain pooled ad x scope pairs


def test_nothing_visible_after_cutoff(repo, requests):
    for case in requests.values():
        repo.set_case(case)
        cutoff = case.as_of.isoformat()
        assert all(r["reported_on"] <= cutoff for r in repo.outcome_snapshots())
        assert all(r["reported_on"] <= cutoff for r in repo.secondary_snapshots())
        assert all(r["reported_on"] <= cutoff for r in repo.video_segments())
        assert all(r["delivery_date"] <= cutoff for r in repo.deliveries())


def test_pending_never_has_a_value_counted(repo, requests):
    for case in requests.values():
        repo.set_case(case)
        for r in repo.delivery_metrics():
            if r["secondary_status"] != "confirmed":
                assert r["secondary_rate_pct"] is None or r["secondary_status"] == "pending"
            if r["outcome_status"] != "confirmed":
                assert r["cost_per_outcome"] is None


def test_upcoming_limit_is_not_binding(repo, requests):
    # scope_1017 / ad_50: provisional $125, then $0 (in effect), then $125 announced for later
    case = next(
        c
        for c in requests.values()
        if any(s["scope_id"] == "scope_1017" for s in (repo.set_case(c), repo.scopes())[1])
    )
    repo.set_case(case)
    slot = by([s for s in repo.slots() if s["scope_id"] == "scope_1017"], "ad_id")["ad_50"]
    assert slot["ad_limit_usd"] == 0
    assert slot["effective_cap_usd"] == 0
    assert slot["upcoming_limit_usd"] == 125
    assert slot["upcoming_limit_effective_on"] > case.as_of.isoformat()


def test_every_case_has_a_brief_and_target_metrics(repo, requests):
    for case in requests.values():
        repo.set_case(case)
        assert "Success criteria" in repo.brief(case.campaign_id)


def test_requires_case_before_query():
    fresh = Repository(DATASET)
    with pytest.raises(RuntimeError):
        fresh.slots()
