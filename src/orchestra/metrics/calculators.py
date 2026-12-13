"""Pure metric math. Limit checks use exact fractions, so a value exactly at a limit is judged
correctly. Reported values are rounded like Python's round() on a float, which is how the worked
samples were produced (1/32 -> 3.12, not 3.13)."""

from __future__ import annotations

import math
from datetime import date
from fractions import Fraction
from typing import Literal

Operator = Literal["<=", ">="]
Timing = Literal["before_deadline", "after_deadline"]


def _frac(x: float | int | str | Fraction) -> Fraction:
    return x if isinstance(x, Fraction) else Fraction(str(x))


def round2(x: Fraction) -> float:
    return round(float(x), 2)


def rate_pct(numerator: float | None, denominator: float | None) -> float | None:
    """Percentage rounded to 2 places; None when it cannot be computed."""
    if numerator is None or not denominator:
        return None
    return round2(Fraction(100) * _frac(numerator) / _frac(denominator))


def cost_per_outcome(spend_usd: float | None, outcomes: float | None) -> float | None:
    if spend_usd is None or not outcomes or outcomes <= 0:
        return None
    return round2(_frac(spend_usd) / _frac(outcomes))


def net_value(
    outcomes: float | None,
    spend_usd: float | None,
    value_per_outcome: float | None,
    incentive_per_outcome: float | None = None,
) -> float | None:
    """outcomes x (value - incentive) - spend."""
    if outcomes is None or spend_usd is None or value_per_outcome is None:
        return None
    per_outcome = _frac(value_per_outcome) - _frac(incentive_per_outcome or 0)
    return round2(_frac(outcomes) * per_outcome - _frac(spend_usd))


def net_value_per_dollar(net: float | None, spend_usd: float | None) -> float | None:
    if net is None or not spend_usd:
        return None
    return round2(_frac(net) / _frac(spend_usd))


def project_outcomes(price_usd: float, outcomes: float, spend_usd: float) -> int | None:
    """Whole outcomes a reservation price would buy at the historical outcomes-per-dollar."""
    if not spend_usd or spend_usd <= 0:
        return None
    return math.floor(_frac(price_usd) * _frac(outcomes) / _frac(spend_usd))


def meets_limit(
    numerator: float | None, denominator: float | None, operator: Operator, limit_pct: float
) -> bool | None:
    """True/False from the exact ratio; None when the evidence cannot establish either."""
    if numerator is None or not denominator:
        return None
    share = _frac(numerator) / _frac(denominator)
    bound = _frac(limit_pct) / 100
    return share <= bound if operator == "<=" else share >= bound


def limit_boundary_count(denominator: int, operator: Operator, limit_pct: float) -> int:
    """For '<=': the largest numerator still within the limit. For '>=': the smallest
    numerator that reaches it. Answers 'how many late orders could this cohort tolerate?'"""
    exact = _frac(limit_pct) * denominator / 100
    return math.floor(exact) if operator == "<=" else math.ceil(exact)


def timing_vs_deadline(settles_on: str | None, deadline: date) -> Timing | None:
    """Whether a pending report or upcoming limit lands in time for the decision."""
    if not settles_on:
        return None
    return "before_deadline" if date.fromisoformat(settles_on) <= deadline else "after_deadline"
