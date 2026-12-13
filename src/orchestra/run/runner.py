"""Sequential runner with a per-case checkpoint, so a run can stop and resume.

A model-quota or outage stop (LLMUnavailable) ends the run cleanly and keeps everything finished.
Any other unexpected error in one case is recorded and that case gets a model-free reference plan,
so one bad case never stops the other 499.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from orchestra.data.repository import Repository
from orchestra.graph.build import deterministic_plan
from orchestra.llm.types import LLMUnavailable
from orchestra.schemas.output import OUTPUT_COLUMNS, plan_to_row
from orchestra.schemas.request import MarketingRequest


class RunSummary(BaseModel):
    done: int = 0
    skipped: int = 0
    errors: int = 0
    stopped: bool = False
    stop_reason: str | None = None


def load_checkpoint(path: str | Path) -> dict[str, dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["case_id"]] = rec  # a later line replaces an earlier one
    return out


def _append(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_cases(
    requests: Iterable[MarketingRequest],
    graph,
    repo: Repository,
    checkpoint: str | Path,
    *,
    on_case: Callable[[MarketingRequest, dict[str, Any]], None] | None = None,
) -> RunSummary:
    ckpt = Path(checkpoint)
    finished = load_checkpoint(ckpt)
    summary = RunSummary()
    for req in requests:
        if req.case_id in finished:
            summary.skipped += 1
            continue
        try:
            state = graph.invoke({"request": req})
            rec = {"case_id": req.case_id, "row": state["row"], "meta": state["meta"]}
        except LLMUnavailable as exc:
            summary.stopped, summary.stop_reason = True, str(exc)
            break
        except Exception as exc:  # noqa: BLE001 - one bad case must not stop the run
            plan = deterministic_plan(
                req, repo, f"an unexpected error occurred: {type(exc).__name__}"
            )
            rec = {
                "case_id": req.case_id,
                "row": plan_to_row(req.case_id, plan),
                "meta": {"error": f"{type(exc).__name__}: {exc}", "fallback": True},
            }
            summary.errors += 1
        _append(ckpt, rec)
        summary.done += 1
        if on_case:
            on_case(req, rec)
    return summary


def write_output_csv(
    checkpoint: str | Path, case_order: Iterable[str], path: str | Path
) -> tuple[int, list[str]]:
    """Write output.csv in request order. Returns (rows written, case ids still missing)."""
    done = load_checkpoint(checkpoint)
    out, missing = Path(path), []
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        w.writeheader()
        n = 0
        for cid in case_order:
            if cid in done:
                w.writerow(done[cid]["row"])
                n += 1
            else:
                missing.append(cid)
    return n, missing
