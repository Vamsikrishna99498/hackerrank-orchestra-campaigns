"""LangGraph Studio entry point (`langgraph dev`).

Studio input is just `{"case_id": "case_17"}`: a code step looks the request up in the dataset CSVs
(scored and worked-sample requests share no ids), then runs the same agent graph used for the real
run, so every node (guards, interpret, judge, plan, write) can be stepped through and inspected.
The model client reads its key from the environment variable named in the settings; no key is
stored or printed here.
"""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from orchestra.config import load_settings
from orchestra.creative.store import CreativeStore
from orchestra.data.repository import Repository
from orchestra.graph.build import CaseState, build_graph
from orchestra.llm.client import LLMClient
from orchestra.llm.factory import build_client
from orchestra.schemas.request import MarketingRequest, load_requests

REQUEST_FILES = ("marketing_requests.csv", "sample_marketing_requests.csv")


class StudioInput(TypedDict):
    case_id: str


class StudioState(CaseState, total=False):
    case_id: str


def load_request_index(dataset_dir: str | Path) -> dict[str, MarketingRequest]:
    index: dict[str, MarketingRequest] = {}
    for name in REQUEST_FILES:
        path = Path(dataset_dir) / name
        if path.exists():
            index.update({r.case_id: r for r in load_requests(path)})
    return index


def build_studio_graph(
    client: LLMClient,
    repo: Repository,
    index: dict[str, MarketingRequest],
    store: CreativeStore | None = None,
):
    agent = build_graph(client, repo, store)

    def load_case(state: StudioInput) -> dict[str, MarketingRequest]:
        case_id = state["case_id"].strip()
        if case_id not in index:
            raise KeyError(f"unknown case_id {case_id!r}; try one of {sorted(index)[:5]} ...")
        return {"request": index[case_id]}

    g = StateGraph(StudioState, input_schema=StudioInput)
    g.add_node("load_case", load_case)
    g.add_node("agent", agent)
    g.add_edge(START, "load_case")
    g.add_edge("load_case", "agent")
    g.add_edge("agent", END)
    return g.compile()


def make_graph():
    """Factory named in langgraph.json."""
    s = load_settings()
    return build_studio_graph(
        build_client(s),
        Repository(s.dataset_dir),
        load_request_index(s.dataset_dir),
        CreativeStore("artifacts/creative"),
    )
