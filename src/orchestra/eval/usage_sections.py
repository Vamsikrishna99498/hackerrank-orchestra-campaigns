"""Split the usage log into the final 500-request run and the one-time creative preprocessing."""

from __future__ import annotations

from pathlib import Path

from orchestra.llm.usage import UsageLog, UsageRecord


def build_sections(
    log_path: str | Path, n_requests: int, snapshot: str | Path = "outputs/usage_before_500.jsonl"
) -> list[tuple[str, list[UsageRecord], int]]:
    records = UsageLog(log_path).records()
    before = len(UsageLog(snapshot).records()) if Path(snapshot).exists() else 0
    main = [r for r in records[before:] if not r.label.startswith("creative:")]
    prep = [r for r in records if r.label.startswith("creative:")]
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
