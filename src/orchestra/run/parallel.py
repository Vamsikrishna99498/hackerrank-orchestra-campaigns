"""Parallel runner: several models, several threads per model, one shared checkpoint.

Each model has its own client (its own quota and pace); each thread has its own repository.
If a model runs out of quota its worker stops and puts the case back, so the other models carry
on. A wall-clock deadline lets the caller keep whatever finished and fill the rest rule-based.
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from orchestra.graph.build import deterministic_plan
from orchestra.llm.types import LLMUnavailable
from orchestra.run.runner import RunSummary, _append, load_checkpoint
from orchestra.schemas.output import plan_to_row
from orchestra.schemas.request import MarketingRequest


class WorkerSpec(BaseModel):
    model: str
    rpm: int
    threads: int
    provider: str = "google_genai"
    key_env: str = "GOOGLE_API_KEY"

    @property
    def name(self) -> str:
        return f"{self.provider}/{self.model}"

    @classmethod
    def parse(cls, text: str) -> WorkerSpec:
        """provider|model|KEY_ENV|rpm|threads"""
        provider, model, key_env, rpm, threads = text.split("|")
        return cls(
            provider=provider, model=model, key_env=key_env, rpm=int(rpm), threads=int(threads)
        )


def run_parallel(
    requests: list[MarketingRequest],
    specs: list[WorkerSpec],
    build_worker: Callable[[WorkerSpec], tuple[Any, Any]],
    checkpoint: str | Path,
    *,
    deadline: float | None = None,
    on_case: Callable[[MarketingRequest, dict[str, Any]], None] | None = None,
) -> RunSummary:
    """build_worker(spec) -> (graph, repo); it is called inside each worker thread."""
    ckpt = Path(checkpoint)
    finished = load_checkpoint(ckpt)
    todo: queue.Queue[MarketingRequest] = queue.Queue()
    summary = RunSummary()
    for r in requests:
        if r.case_id in finished:
            summary.skipped += 1
        else:
            todo.put(r)
    lock = threading.Lock()
    dead: list[str] = []

    def work(spec: WorkerSpec) -> None:
        graph, repo = build_worker(spec)
        while deadline is None or time.time() < deadline:
            try:
                req = todo.get_nowait()
            except queue.Empty:
                return
            try:
                state = graph.invoke({"request": req})
                rec = {"case_id": req.case_id, "row": state["row"], "meta": state["meta"]}
                rec["meta"]["model"] = spec.name
            except LLMUnavailable as exc:
                todo.put(req)  # another model takes it
                with lock:
                    dead.append(f"{spec.name}: {exc}"[:200])
                return
            except Exception as exc:  # noqa: BLE001 - one bad case must not stop the run
                plan = deterministic_plan(
                    req, repo, f"an unexpected error occurred: {type(exc).__name__}"
                )
                rec = {
                    "case_id": req.case_id,
                    "row": plan_to_row(req.case_id, plan),
                    "meta": {
                        "error": f"{type(exc).__name__}: {exc}",
                        "fallback": True,
                        "model": spec.name,
                    },
                }
                with lock:
                    summary.errors += 1
            with lock:
                _append(ckpt, rec)
                summary.done += 1
            if on_case:
                on_case(req, rec)

    threads = [
        threading.Thread(target=work, args=(spec,), daemon=True)
        for spec in specs
        for _ in range(spec.threads)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=None if deadline is None else max(deadline - time.time(), 0) + 120)
    if not todo.empty():
        summary.stopped = True
        summary.stop_reason = f"{todo.qsize()} case(s) not run. " + " | ".join(dead[:3])
    return summary
