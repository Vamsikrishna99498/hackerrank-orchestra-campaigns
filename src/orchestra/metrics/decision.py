"""Turn pooled view rows into decision_metrics_json rows."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from orchestra.metrics import calculators as calc
from orchestra.schemas.output import (
    DecisionMetricRow,
    MetricStatus,
    PrimaryMetric,
    Scope,
    SecondaryMetric,
)
from orchestra.schemas.request import MarketingRequest

_STATUS: dict[str, MetricStatus] = {
    "confirmed": "confirmed",
    "pending": "pending",
    "unavailable": "unavailable",
    "partial": "partial_window",  # some deliveries of the pair are not yet settled
}


def _per_ad(value: Mapping[str, float] | float | None, ad_id: str) -> float | None:
    return value.get(ad_id) if isinstance(value, Mapping) else value


def _as_int(x: float | None) -> int | None:
    return None if x is None else int(x)


def build_decision_metrics(
    request: MarketingRequest,
    pooled_rows: list[dict[str, Any]],
    *,
    value_per_outcome: Mapping[str, float] | float | None = None,
    incentive_per_outcome: float | None = None,
) -> list[DecisionMetricRow]:
    """One row per ad x scope. `value_per_outcome` may be a single number or a per-ad mapping
    (per-ad values often live in the question text and are extracted upstream)."""
    if value_per_outcome is None:
        value_per_outcome = request.outcome_value_usd
    if incentive_per_outcome is None:
        incentive_per_outcome = request.incentive_cost_usd
    rows: list[DecisionMetricRow] = []
    for p in pooled_rows:
        outcomes, spend = p["outcomes"], p["spend_confirmed_usd"]
        primary_status = _STATUS[p["outcome_status"]]
        if request.objective == "cost_per_outcome":
            value, unit = calc.cost_per_outcome(spend, outcomes), "USD"
        elif request.objective == "net_value":
            per_ad = _per_ad(value_per_outcome, p["ad_id"])
            if per_ad is None:
                per_ad = request.outcome_value_usd
            value = calc.net_value(outcomes, spend, per_ad, incentive_per_outcome)
            unit = "USD"
            if value is None and primary_status == "confirmed":
                primary_status = "unavailable"  # outcomes known, but no value per outcome
        else:
            value, unit = _as_int(outcomes), "count"
        if primary_status in ("pending", "unavailable"):
            value = None

        sec_status = _STATUS[p["secondary_status"]]
        num, den = p["secondary_numerator"], p["secondary_denominator"]
        rate = calc.rate_pct(num, den) if sec_status != "unavailable" else None
        verdict = (
            calc.meets_limit(num, den, request.secondary_operator, request.secondary_limit_pct)
            if sec_status == "confirmed"
            else None
        )
        rows.append(
            DecisionMetricRow(
                ad_variant_id=p["ad_id"],
                scope=Scope(scope_id=p["scope_id"]),
                spend_usd=spend,
                qualifying_outcomes=_as_int(outcomes),
                primary=PrimaryMetric(
                    name=request.objective, value=value, unit=unit, status=primary_status
                ),
                secondary=SecondaryMetric(
                    name=request.secondary_metric,
                    value=rate,
                    status=sec_status,
                    operator=request.secondary_operator,
                    limit=request.secondary_limit_pct,
                    meets_limit=verdict,
                ),
            )
        )
    return rows


def build_case_metrics(
    request: MarketingRequest,
    repo: Any,
    *,
    value_per_outcome: Mapping[str, float] | float | None = None,
    incentive_per_outcome: float | None = None,
) -> list[DecisionMetricRow]:
    """decision_metrics_json rows for the current case: every ELIGIBLE (scope, ad) slot with
    deliveries, one row per pair. (The worked samples list exactly these slots.)"""
    eligible = {(s["scope_id"], s["ad_id"]) for s in repo.slots() if s["eligible"] != 0}
    pooled = [p for p in repo.pooled_metrics() if (p["scope_id"], p["ad_id"]) in eligible]
    return build_decision_metrics(
        request,
        pooled,
        value_per_outcome=value_per_outcome,
        incentive_per_outcome=incentive_per_outcome,
    )
