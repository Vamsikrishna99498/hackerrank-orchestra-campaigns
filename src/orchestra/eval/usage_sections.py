"""Split the usage log into the final 500-request run and the one-time creative preprocessing."""

from __future__ import annotations

from pathlib import Path

from orchestra.llm.usage import UsageLog, UsageRecord

ARCHIVED_LOG = "old_outputs/outputs/usage.jsonl"  # holds the one-time creative preprocessing calls


def build_sections(
    log_path: str | Path,
    n_requests: int,
    snapshot: str | Path = "outputs/usage_before_500.jsonl",
    archived_log: str | Path = ARCHIVED_LOG,
) -> list[tuple[str, list[UsageRecord], int]]:
    records = UsageLog(log_path).records()
    before = len(UsageLog(snapshot).records()) if Path(snapshot).exists() else 0
    main = [r for r in records[before:] if not r.label.startswith("creative:")]
    prep = [r for r in records if r.label.startswith("creative:")]
    if not prep and Path(archived_log).exists():
        prep = [r for r in UsageLog(archived_log).records() if r.label.startswith("creative:")]
    return [
        (
            f"Final full-dataset run (the run that produced output.csv): {n_requests} requests",
            main,
            n_requests,
        ),
        (
            "One-time creative preprocessing (88 media files, vision descriptions cached and reused)",
            prep,
            88,
        ),
    ]


def plan_call_profile(records: list[UsageRecord]) -> dict[str, tuple[int, int]]:
    """Per model: (number of planner calls, average output tokens per planner call)."""
    out: dict[str, list[int]] = {}
    for r in records:
        if r.label == "N7:plan":
            out.setdefault(r.model, []).append(r.output_tokens)
    return {m: (len(v), sum(v) // len(v)) for m, v in out.items()}
