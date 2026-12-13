import time
from pathlib import Path

import pytest

from orchestra.creative.store import CreativeStore
from orchestra.data.repository import Repository
from orchestra.graph.build import build_graph
from orchestra.graph.plan import PlannerOutput
from orchestra.llm.client import LLMClient
from orchestra.llm.fake import FakeBackend
from orchestra.run.parallel import WorkerSpec, run_parallel
from orchestra.run.runner import load_checkpoint
from orchestra.schemas.case_card import Ask, CaseCard
from orchestra.schemas.judge import JudgeVerdict
from orchestra.schemas.request import load_requests

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"
pytestmark = pytest.mark.skipif(not DATASET.exists(), reason="dataset/ not present")


def ok(messages, schema):
    if schema is CaseCard:
        return CaseCard(asks=[Ask(kind="allocate", detail="x")])
    if schema is JudgeVerdict:
        return JudgeVerdict(choices=[])
    return PlannerOutput(allocations=[], rationale="Hold the budget; nothing is fundable here.")


def down(messages, schema):
    raise RuntimeError("429 RESOURCE_EXHAUSTED")


def make_build(clients):
    store = CreativeStore(ROOT / "artifacts/creative")

    def build(spec):
        repo = Repository(DATASET)
        return build_graph(clients[spec.model], repo, store), repo

    return build


def test_spec_parsing_carries_provider_and_key_variable():
    s = WorkerSpec.parse("mistralai|mistral-small-latest|MISTRAL_API_KEY|60|3")
    assert (s.provider, s.model, s.key_env, s.rpm, s.threads) == (
        "mistralai", "mistral-small-latest", "MISTRAL_API_KEY", 60, 3,
    )  # fmt: skip
    assert s.name == "mistralai/mistral-small-latest"


def test_every_case_runs_once_and_a_dead_model_hands_over(tmp_path):
    requests = load_requests(DATASET / "sample_marketing_requests.csv")[:6]
    clients = {
        "good": LLMClient(FakeBackend(ok, "good"), requests_per_minute=0, sleep=lambda s: None),
        "dead": LLMClient(
            FakeBackend(down, "dead"), requests_per_minute=0, sleep=lambda s: None, max_retries=0
        ),
    }
    build = make_build(clients)
    specs = [WorkerSpec(model="dead", rpm=0, threads=1), WorkerSpec(model="good", rpm=0, threads=2)]
    ckpt = tmp_path / "c.jsonl"
    summary = run_parallel(requests, specs, build, ckpt)
    done = load_checkpoint(ckpt)
    assert set(done) == {r.case_id for r in requests} and summary.done == 6
    assert not summary.stopped
    assert {rec["meta"]["model"] for rec in done.values()} == {"google_genai/good"}
    again = run_parallel(requests, specs, build, ckpt)
    assert again.done == 0 and again.skipped == 6  # resume does no new work


def test_a_deadline_stops_cleanly_and_leaves_the_rest_for_later(tmp_path):
    requests = load_requests(DATASET / "sample_marketing_requests.csv")[:4]
    clients = {
        "good": LLMClient(FakeBackend(ok, "good"), requests_per_minute=0, sleep=lambda s: None)
    }
    summary = run_parallel(
        requests, [WorkerSpec(model="good", rpm=0, threads=1)], make_build(clients),
        tmp_path / "c.jsonl", deadline=time.time() - 1,
    )  # fmt: skip
    assert summary.done == 0 and summary.stopped
