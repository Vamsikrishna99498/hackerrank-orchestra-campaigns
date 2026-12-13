"""Output models for the JSON columns of output.csv (shapes from dataset/output_json.md)."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

MetricStatus = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]


class Scope(BaseModel):
    scope_id: str


class PrimaryMetric(BaseModel):
    name: str
    value: float | None
    unit: str
    status: MetricStatus


class SecondaryMetric(BaseModel):
    name: str
    value: float | None
    unit: str = "percent"
    status: MetricStatus
    operator: Literal["<=", ">="]
    limit: float
    meets_limit: bool | None


class DecisionMetricRow(BaseModel):
    ad_variant_id: str
    scope: Scope
    spend_usd: float | None = None
    qualifying_outcomes: int | None = None
    primary: PrimaryMetric
    secondary: SecondaryMetric


# ------------------------------------------------------------------ full plan
class Allocation(BaseModel):
    ad_variant_id: str
    scope: Scope
    allocation_usd: float


class CreativeRecommendation(BaseModel):
    model_config = ConfigDict(extra="allow")

    ad_variant_id: str | None = None
    element: str
    proposed_change: str
    reference: str | None = None  # timestamp window, image detail or line of copy
    reason: str | None = None
    source_id: str | None = None  # the record the idea rests on (also cited in evidence_refs)


class Comparison(BaseModel):
    """A completed comparison (status=analyzed) or a proposed test (status=proposed)."""

    model_config = ConfigDict(extra="allow")

    status: Literal["analyzed", "proposed"]
    comparison_id: str | None = None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: str | None = None
    decision_rule: str | None = None
    estimated_cost_usd: float | None = None
    available_for_test_usd: float | None = None
    fits_budget: bool | None = None
    fits_deadline: bool | None = None


class EvidenceRef(BaseModel):
    source_id: str
    detail: str


class CasePlan(BaseModel):
    allocations: list[Allocation]
    unallocated_budget_usd: float
    decision_metrics: list[DecisionMetricRow]
    creative_recommendations: list[CreativeRecommendation] = Field(default_factory=list)
    comparisons: list[Comparison] = Field(default_factory=list)
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)
    rationale: str


def _tidy(x: Any) -> Any:
    """Whole-number floats print as integers (55.0 -> 55), as in the worked samples."""
    if isinstance(x, float) and x.is_integer():
        return int(x)
    if isinstance(x, dict):
        return {k: _tidy(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_tidy(v) for v in x]
    return x


def _dump(items: list[BaseModel], keep_null: set[str] = frozenset()) -> str:
    rows = []
    for item in items:
        d = item.model_dump(mode="json")
        rows.append({k: v for k, v in d.items() if v is not None or k in keep_null})
    return json.dumps(_tidy(rows), ensure_ascii=False, separators=(",", ":"))


OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def plan_to_row(case_id: str, plan: CasePlan) -> dict[str, Any]:
    """One output.csv row: nulls stay where the guide gives them meaning (metric values,
    meets_limit, a new idea's ad_variant_id, a proposed test's comparison_id)."""
    metrics = []
    for m in plan.decision_metrics:
        d = m.model_dump(mode="json")
        for key in ("spend_usd", "qualifying_outcomes"):
            if d[key] is None:
                del d[key]
        metrics.append(d)
    return {
        "case_id": case_id,
        "allocations_json": _dump(plan.allocations),
        "unallocated_budget_usd": _tidy(round(plan.unallocated_budget_usd, 2)),
        "decision_metrics_json": json.dumps(
            _tidy(metrics), ensure_ascii=False, separators=(",", ":")
        ),
        "creative_recommendations_json": _dump(
            plan.creative_recommendations, keep_null={"ad_variant_id"}
        ),
        "comparisons_json": _dump(plan.comparisons, keep_null={"comparison_id"}),
        "evidence_refs_json": _dump(plan.evidence_refs),
        "rationale": plan.rationale,
    }


def row_to_plan(row: dict[str, Any]) -> CasePlan:
    """Parse an output.csv row back into a CasePlan (raises ValueError on malformed cells)."""
    try:
        return CasePlan(
            allocations=json.loads(row["allocations_json"]),
            unallocated_budget_usd=float(row["unallocated_budget_usd"]),
            decision_metrics=json.loads(row["decision_metrics_json"]),
            creative_recommendations=json.loads(row["creative_recommendations_json"]),
            comparisons=json.loads(row["comparisons_json"]),
            evidence_refs=json.loads(row["evidence_refs_json"]),
            rationale=str(row["rationale"]),
        )
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"malformed row: {exc}") from exc
