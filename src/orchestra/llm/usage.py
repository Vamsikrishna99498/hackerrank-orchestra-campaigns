"""Per-call usage log (JSONL) and the aggregation that feeds evaluation/usage_report.md.

Cached replays are logged with their original token counts and `cached=true`, so a run that is
resumed from the cache still reports the tokens the full run consumed.
"""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field


class UsageRecord(BaseModel):
    ts: str = Field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))
    label: str
    model: str
    input_tokens: int
    output_tokens: int
    cached: bool = False
    case_id: str | None = None


_WRITE_LOCK = threading.Lock()


class UsageLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def record(self, rec: UsageRecord) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _WRITE_LOCK, self.path.open("a", encoding="utf-8") as f:
            f.write(rec.model_dump_json() + "\n")

    def records(self) -> list[UsageRecord]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [UsageRecord.model_validate_json(line) for line in lines if line.strip()]


def summarize(records: list[UsageRecord]) -> dict:
    """Per-model and overall calls and tokens, plus the number of distinct cases."""
    per_model: dict[str, dict[str, int]] = {}
    for r in records:
        m = per_model.setdefault(
            r.model, {"calls": 0, "cached_calls": 0, "input_tokens": 0, "output_tokens": 0}
        )
        m["calls"] += 1
        m["cached_calls"] += r.cached
        m["input_tokens"] += r.input_tokens
        m["output_tokens"] += r.output_tokens
    total = {
        k: sum(m[k] for m in per_model.values())
        for k in ("calls", "cached_calls", "input_tokens", "output_tokens")
    }
    total["total_tokens"] = total["input_tokens"] + total["output_tokens"]
    return {
        "per_model": per_model,
        "total": total,
        "cases": len({r.case_id for r in records if r.case_id}),
    }
