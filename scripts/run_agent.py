"""Run the agent over requests, one case at a time, with a resumable checkpoint.

  uv run python scripts/run_agent.py --samples --case-ids case_01,case_12 --dry-run
  uv run python scripts/run_agent.py --samples --case-ids case_01,case_12
  uv run python scripts/run_agent.py                       # all 500 scored requests

--dry-run lists what would run and makes no model call.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from orchestra.config import load_settings
from orchestra.creative.store import CreativeStore
from orchestra.data.repository import Repository
from orchestra.graph.build import build_graph
from orchestra.llm.factory import build_client
from orchestra.llm.usage import UsageLog, summarize
from orchestra.run.runner import load_checkpoint, run_cases, write_output_csv
from orchestra.schemas.request import load_requests


def compare(case_id: str, rec: dict, sample_row: pd.Series) -> None:
    got, want = rec["row"], sample_row
    alloc = lambda s: sorted(  # noqa: E731
        (a["scope"]["scope_id"], a["ad_variant_id"], a["allocation_usd"]) for a in json.loads(s)
    )
    kinds = lambda s: sorted(c["status"] for c in json.loads(s))  # noqa: E731
    print(f"\n=== {case_id}")
    print(
        f"allocations match sample : {alloc(got['allocations_json']) == alloc(want.allocations_json)}"
    )
    print(
        f"unallocated              : mine {got['unallocated_budget_usd']} | sample {want.unallocated_budget_usd}"
    )
    print(
        f"comparisons (status)     : mine {kinds(got['comparisons_json'])} | sample {kinds(want.comparisons_json)}"
    )
    print(
        f"creative recs            : mine {len(json.loads(got['creative_recommendations_json']))} | sample {len(json.loads(want.creative_recommendations_json))}"
    )
    print(
        f"evidence refs            : mine {len(json.loads(got['evidence_refs_json']))} | sample {len(json.loads(want.evidence_refs_json))}"
    )
    m = rec["meta"]
    print(
        f"attempts {m.get('attempts')} fallback {m.get('fallback')} judge_called {m.get('judge_called')} violations {[v['code'] for v in m.get('violations', [])]}"
    )
    print(f"MY RATIONALE    : {got['rationale']}")
    print(f"SAMPLE RATIONALE: {want.rationale}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", action="store_true", help="use the 37 sample requests")
    ap.add_argument("--case-ids", default="", help="comma-separated case ids to run")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    settings = load_settings()
    base = "sample_marketing_requests.csv" if args.samples else "marketing_requests.csv"
    requests = load_requests(Path(settings.dataset_dir) / base)
    if args.case_ids:
        want = [c.strip() for c in args.case_ids.split(",") if c.strip()]
        requests = [r for r in requests if r.case_id in want]
    if args.limit:
        requests = requests[: args.limit]
    tag = "samples" if args.samples else "scored"
    ckpt = args.checkpoint or f"checkpoints/{tag}.jsonl"
    out = args.out or f"outputs/output_{tag}.csv"

    done = load_checkpoint(ckpt)
    todo = [r for r in requests if r.case_id not in done]
    print(
        f"model: {settings.llm_provider}/{settings.llm_model} | {len(requests)} case(s), "
        f"{len(requests) - len(todo)} already done, {len(todo)} to run | checkpoint {ckpt}"
    )
    print(
        f"expected model calls: about {len(todo) * 2}-{len(todo) * 3} (N2 + N7 each case, N4 for ~1 in 4)"
    )
    if args.dry_run:
        print("dry run: " + ", ".join(r.case_id for r in todo))
        return 0

    repo = Repository(settings.dataset_dir)
    graph = build_graph(build_client(settings), repo, CreativeStore("artifacts/creative"))
    summary = run_cases(
        todo, graph, repo, ckpt, on_case=lambda r, rec: print(f"done {r.case_id}", flush=True)
    )
    n, missing = write_output_csv(ckpt, [r.case_id for r in requests], out)
    print(f"\n{summary.model_dump()}\nwrote {n} row(s) to {out}; not yet run: {len(missing)}")
    s = summarize(UsageLog(settings.usage_log_path).records())
    print("usage so far:", s["total"], s["per_model"])
    if args.samples:
        answers = pd.read_csv(Path(settings.dataset_dir) / "sample_output.csv").set_index("case_id")
        for cid, rec in load_checkpoint(ckpt).items():
            if cid in answers.index and cid in {r.case_id for r in requests}:
                compare(cid, rec, answers.loc[cid])
    return 2 if summary.stopped else 0


if __name__ == "__main__":
    sys.exit(main())
