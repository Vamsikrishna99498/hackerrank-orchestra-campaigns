"""Score an output row against the worked sample answer for the same case."""

from __future__ import annotations

import json
from typing import Any


def _alloc(cell: str) -> dict[tuple[str, str], float]:
    return {
        (a["scope"]["scope_id"], a["ad_variant_id"]): float(a["allocation_usd"])
        for a in json.loads(cell)
    }


def calibrate(row: dict[str, Any], want: dict[str, Any]) -> dict[str, Any]:
    mine, theirs = _alloc(row["allocations_json"]), _alloc(want["allocations_json"])
    m = {
        (x["scope"]["scope_id"], x["ad_variant_id"]): x
        for x in json.loads(row["decision_metrics_json"])
    }
    w = {
        (x["scope"]["scope_id"], x["ad_variant_id"]): x
        for x in json.loads(want["decision_metrics_json"])
    }
    same_metrics = sum(
        k in m
        and m[k]["primary"]["value"] == w[k]["primary"]["value"]
        and m[k]["secondary"]["value"] == w[k]["secondary"]["value"]
        and m[k]["secondary"]["meets_limit"] == w[k]["secondary"]["meets_limit"]
        and m[k]["secondary"]["status"] == w[k]["secondary"]["status"]
        for k in w
    )
    ref_m = {r["source_id"] for r in json.loads(row["evidence_refs_json"])}
    ref_w = {r["source_id"] for r in json.loads(want["evidence_refs_json"])}
    kinds = lambda cell: sorted(c["status"] for c in json.loads(cell))  # noqa: E731
    return {
        "alloc_exact": mine == theirs,
        "alloc_same_slots": mine.keys() == theirs.keys(),
        "unallocated_equal": abs(
            float(row["unallocated_budget_usd"]) - float(want["unallocated_budget_usd"])
        )
        < 0.011,
        "metrics_rows_equal": same_metrics,
        "metrics_rows_total": len(w),
        "evidence_recall": (len(ref_m & ref_w) / len(ref_w)) if ref_w else 1.0,
        "comparison_kinds_equal": kinds(row["comparisons_json"]) == kinds(want["comparisons_json"]),
        "creative_rec_presence_equal": bool(json.loads(row["creative_recommendations_json"]))
        == bool(json.loads(want["creative_recommendations_json"])),
    }
