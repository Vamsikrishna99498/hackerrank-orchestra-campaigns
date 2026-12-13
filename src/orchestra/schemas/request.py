"""Typed view of one row of marketing_requests.csv."""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, field_validator

Objective = Literal["cost_per_outcome", "net_value", "max_confirmed_outcomes"]


class MarketingRequest(BaseModel):
    case_id: str
    campaign_id: str
    question: str
    as_of: date
    decision_deadline: date
    budget_usd: float
    objective: Objective
    success_event: str
    outcome_value_usd: float | None = None
    incentive_cost_usd: float | None = None
    secondary_metric: str
    secondary_operator: Literal["<=", ">="]
    secondary_limit_pct: float

    @field_validator("outcome_value_usd", "incentive_cost_usd", mode="before")
    @classmethod
    def _blank_is_none(cls, v: object) -> object:
        return None if v in ("", None) else v


def load_requests(path: str | Path) -> list[MarketingRequest]:
    with open(path, newline="", encoding="utf-8") as f:
        return [MarketingRequest.model_validate(row) for row in csv.DictReader(f)]
