"""Output models for the JSON columns of output.csv (shapes from dataset/output_json.md)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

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
