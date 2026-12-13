"""Reference allocation: what a plain rule would fund. The planner LLM starts from this and
adjusts for rules written in the question; the verifier checks the result either way.

Rule (reproduces all 37 worked sample plans): keep slots whose primary is confirmed and whose
secondary limit is met; rank by the client's objective; fill each slot up to the smallest of
the remaining budget, the scope's remaining total cap and the ad's own limit.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from pydantic import BaseModel, Field

from orchestra.schemas.output import Allocation, DecisionMetricRow, Scope
from orchestra.schemas.request import MarketingRequest

Slot = tuple[str, str]  # (scope_id, ad_id)


class SharedCap(BaseModel):
    """One cap covering several ads together, across all scopes."""

    ad_ids: list[str]
    cap_usd: float


class AllocationConstraints(BaseModel):
    """Rules extracted from the question text (by the interpret node)."""

    min_confirmed_outcomes: int | None = None
    max_placements: int | None = None
    exclude: list[Slot] = Field(default_factory=list)
    exclude_ads: list[str] = Field(default_factory=list)
    priority_order: list[Slot] = Field(default_factory=list)  # funded first, in this order
    priority_scopes: list[str] = Field(default_factory=list)  # scopes booked first, in order
    shared_caps: list[SharedCap] = Field(default_factory=list)


def _rank(request: MarketingRequest, m: DecisionMetricRow) -> tuple:
    value = m.primary.value or 0.0
    if request.objective == "cost_per_outcome":
        lead = value  # lower is better
    elif request.objective == "net_value":
        lead = -value / (m.spend_usd or 1.0)  # higher net value per dollar of spend is better
    else:
        lead = -value  # more confirmed outcomes is better
    return (lead, -(m.qualifying_outcomes or 0), m.scope.scope_id, m.ad_variant_id)


def fundable(m: DecisionMetricRow, constraints: AllocationConstraints | None = None) -> bool:
    c = constraints or AllocationConstraints()
    if (m.scope.scope_id, m.ad_variant_id) in {tuple(x) for x in c.exclude}:
        return False
    if m.ad_variant_id in c.exclude_ads:
        return False
    if m.primary.status != "confirmed" or m.primary.value is None:
        return False
    if m.secondary.meets_limit is not True:
        return False
    return not (
        c.min_confirmed_outcomes is not None
        and (m.qualifying_outcomes or 0) < c.min_confirmed_outcomes
    )


def baseline_allocation(
    request: MarketingRequest,
    metrics: list[DecisionMetricRow],
    slots: list[dict[str, Any]],
    constraints: AllocationConstraints | None = None,
) -> list[Allocation]:
    c = constraints or AllocationConstraints()
    by_slot = {(s["scope_id"], s["ad_id"]): s for s in slots}
    candidates = [m for m in metrics if fundable(m, c)]
    order = {tuple(k): i for i, k in enumerate(c.priority_order)}
    scope_order = {s: i for i, s in enumerate(c.priority_scopes)}
    candidates.sort(
        key=lambda m: (
            order.get((m.scope.scope_id, m.ad_variant_id), len(order)),
            scope_order.get(m.scope.scope_id, len(scope_order)),
            _rank(request, m),
        )
    )
    shared_used: Counter[int] = Counter()
    left = request.budget_usd
    used: Counter[str] = Counter()
    result: list[Allocation] = []
    for m in candidates:
        if c.max_placements is not None and len(result) >= c.max_placements:
            break
        slot = by_slot[(m.scope.scope_id, m.ad_variant_id)]
        scope_cap, ad_cap = slot["scope_cap_usd"], slot["ad_limit_usd"]
        room = min(
            left,
            scope_cap - used[m.scope.scope_id] if scope_cap is not None else left,
            ad_cap if ad_cap is not None else left,
        )
        covering = [i for i, sc in enumerate(c.shared_caps) if m.ad_variant_id in sc.ad_ids]
        for i in covering:
            room = min(room, c.shared_caps[i].cap_usd - shared_used[i])
        room = round(room, 2)
        if room > 0:
            result.append(
                Allocation(
                    ad_variant_id=m.ad_variant_id,
                    scope=Scope(scope_id=m.scope.scope_id),
                    allocation_usd=room,
                )
            )
            left = round(left - room, 2)
            used[m.scope.scope_id] += room
            for i in covering:
                shared_used[i] += room
    return result
