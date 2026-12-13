import json
from pathlib import Path

import pytest

from orchestra.creative.store import CreativeStore
from orchestra.data.repository import Repository
from orchestra.schemas.request import load_requests
from orchestra.tools.retrieval import make_tools

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"
pytestmark = pytest.mark.skipif(not DATASET.exists(), reason="dataset/ not present")


@pytest.fixture(scope="module")
def tools():
    repo = Repository(DATASET)
    req = {r.case_id: r for r in load_requests(DATASET / "sample_marketing_requests.csv")}[
        "case_01"
    ]
    repo.set_case(req)
    return {t.name: t for t in make_tools(repo, CreativeStore(ROOT / "artifacts/creative"))}


def test_every_retrieval_tool_is_registered(tools):
    assert set(tools) == {
        "get_brief", "get_scopes", "query_performance", "get_reports",
        "get_spend_limits", "get_ab_test", "inspect_creative",
    }  # fmt: skip


def test_brief_and_performance_come_back_at_the_cutoff(tools):
    assert "Starbucks" in tools["get_brief"].invoke({})
    rows = json.loads(tools["query_performance"].invoke({"pooled": False, "scope_id": "scope_29"}))
    assert {r["delivery_id"] for r in rows} == {"delivery_03", "delivery_04"}
    pending = next(r for r in rows if r["delivery_id"] == "delivery_04")
    assert pending["secondary_status"] == "pending"  # not yet settled at the cutoff


def test_reports_ab_test_and_creative_tools(tools):
    reports = json.loads(tools["get_reports"].invoke({"delivery_id": "delivery_01"}))
    assert reports["outcomes"] and reports["secondary"]
    assert json.loads(tools["get_ab_test"].invoke({}))[0]["comparison_id"] == "ab-test_01"
    creative = json.loads(tools["inspect_creative"].invoke({"ad_id": "ad_13"}))
    assert creative["media"][0]["kind"] == "video" and creative["video_segments"]
    assert "error" in json.loads(tools["inspect_creative"].invoke({"ad_id": "ad_000"}))
