"""Code-owned parts of the plan: evidence refs, test arithmetic, deviation checks, and the
context text the planner reads. The model never writes numbers that code can compute."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from pydantic import BaseModel

from orchestra.data.repository import Repository
from orchestra.metrics.allocate import AllocationConstraints
from orchestra.schemas.case_card import CaseCard
from orchestra.schemas.output import Allocation, Comparison, DecisionMetricRow, EvidenceRef
from orchestra.schemas.request import MarketingRequest


# ---------------------------------------------------------------- test arithmetic
class TestNumbers(BaseModel):
    __test__ = False  # not a pytest class

    estimated_cost_usd: float
    available_for_test_usd: float
    fits_budget: bool
    days_to_settle: int | None = None
    estimated_ready_on: str | None = None
    fits_deadline: bool | None = None
    assumption: str | None = None


def days_to_settle(repo: Repository) -> int | None:
    """Longest observed delay from delivery to a settled secondary result in this case."""
    delays: list[int] = []
    delivered = {d["delivery_id"]: d["delivery_date"] for d in repo.deliveries()}
    for s in repo.secondary_snapshots():
        day = delivered.get(s["delivery_id"])
        end = s["settles_on"] or s["reported_on"]
        if day and end:
            delays.append((date.fromisoformat(end) - date.fromisoformat(day)).days)
    return max(delays) if delays else None


def test_numbers(
    request: MarketingRequest, card: CaseCard, allocated_usd: float, repo: Repository
) -> TestNumbers | None:
    """Cost of both arms plus fees against the budget left after the rollout, and whether the
    result can be ready by the date the request gives (if any)."""
    t = card.test
    if t.per_arm_media_usd is None:
        return None
    cost = round(2 * t.per_arm_media_usd + (t.one_time_fee_usd or 0), 2)
    available = round(request.budget_usd - allocated_usd, 2)
    nums = TestNumbers(
        estimated_cost_usd=cost, available_for_test_usd=available, fits_budget=cost <= available
    )
    if t.result_needed_by:
        lag = days_to_settle(repo)
        if lag is not None:
            ready = request.as_of + timedelta(days=lag)
            nums.days_to_settle = lag
            nums.estimated_ready_on = ready.isoformat()
            nums.fits_deadline = ready <= date.fromisoformat(t.result_needed_by)
            nums.assumption = (
                f"both arms start at the cutoff ({request.as_of}) and need {lag} days to deliver "
                "and settle, the longest delivery-to-settled delay seen in this campaign"
            )
    return nums


def apply_test_numbers(comparisons: list[Comparison], nums: TestNumbers | None) -> None:
    """Overwrite the model's arithmetic on proposed tests with the code-computed numbers."""
    if nums is None:
        return
    for c in comparisons:
        if c.status != "proposed":
            continue
        c.estimated_cost_usd = nums.estimated_cost_usd
        c.available_for_test_usd = nums.available_for_test_usd
        c.fits_budget = nums.fits_budget
        if nums.fits_deadline is not None:
            c.fits_deadline = nums.fits_deadline
            c.model_extra["estimated_ready_on"] = nums.estimated_ready_on  # type: ignore[index]


# -------------------------------------------------------------- deviation checks
class Deviation(BaseModel):
    ad_variant_id: str
    scope_id: str
    constraint: str


def has_constraints(card: CaseCard) -> bool:
    return bool(
        card.min_confirmed_outcomes is not None
        or card.max_placements is not None
        or card.exclude_ads
        or card.reservation_order_scope_ids
        or card.shared_caps
        or card.creative_requirements
        or card.other_rules
    )


def deviation_violations(
    proposed: list[Allocation],
    baseline: list[Allocation],
    deviations: list[Deviation],
    card: CaseCard,
) -> list[str]:
    """Every difference from the reference allocation must name the request rule behind it."""
    want = {(a.scope.scope_id, a.ad_variant_id): a.allocation_usd for a in baseline}
    got = {(a.scope.scope_id, a.ad_variant_id): a.allocation_usd for a in proposed}
    explained = {(d.scope_id, d.ad_variant_id) for d in deviations if d.constraint.strip()}
    out = []
    for key in sorted(set(want) | set(got)):
        if abs(want.get(key, 0) - got.get(key, 0)) < 0.01:
            continue
        label = f"{key[1]} in {key[0]}: reference {want.get(key, 0)}, proposed {got.get(key, 0)}"
        if not has_constraints(card):
            out.append(f"UNEXPLAINED_DEVIATION {label}; the request states no rule that allows it")
        elif key not in explained:
            out.append(f"UNEXPLAINED_DEVIATION {label}; name the request rule in `deviations`")
    return out


# ------------------------------------------------------------------ evidence refs
def _fmt(x: float | None) -> str:
    return "n/a" if x is None else (str(int(x)) if float(x).is_integer() else f"{x:.2f}")


def auto_evidence_refs(
    request: MarketingRequest,
    metrics: list[DecisionMetricRow],
    allocations: list[Allocation],
    repo: Repository,
) -> list[EvidenceRef]:
    """Accurate, code-written citations for the numbers the decision rests on."""
    scopes = {s["scope_id"]: s for s in repo.scopes()}
    slots = {(s["scope_id"], s["ad_id"]): s for s in repo.slots()}
    funded = {(a.scope.scope_id, a.ad_variant_id) for a in allocations}
    by_slot: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for d in repo.delivery_metrics():
        by_slot.setdefault((d["scope_id"], d["ad_id"]), []).append(d)
    refs: dict[str, str] = {
        request.case_id: (
            f"${_fmt(request.budget_usd)} budget; objective {request.objective}; limit "
            f"{request.secondary_metric} {request.secondary_operator} "
            f"{_fmt(request.secondary_limit_pct)}%; evidence cutoff {request.as_of}"
        )
    }
    for m in metrics:
        key = (m.scope.scope_id, m.ad_variant_id)
        region = scopes[key[0]]["region"]
        for d in by_slot.get(key, []):
            if d["outcome_report_id"]:
                refs[d["outcome_report_id"]] = (
                    f"{key[1]} in {region}: {_fmt(d['outcome_count'])} qualifying outcomes "
                    f"({d['outcome_status']}) from delivery {d['delivery_id']}"
                )
            if d["secondary_report_id"]:
                num, den = d["secondary_numerator"], d["secondary_denominator"]
                text = (
                    f"{key[1]} in {region}: {_fmt(num)} of {_fmt(den)} over "
                    f"{d['secondary_window_days']} days"
                    if d["secondary_status"] == "confirmed"
                    else f"{key[1]} in {region}: {request.secondary_metric} is "
                    f"{d['secondary_status']}; settles {d['secondary_settles_on']}"
                )
                refs[d["secondary_report_id"]] = text
            if key in funded:
                refs[d["delivery_id"]] = (
                    f"{key[1]} ran in {region} on {d['delivery_date']}; ${_fmt(d['spend_usd'])} "
                    f"spent, {d['impressions']} impressions, {d['clicks']} clicks"
                )
        if key in funded:
            s = slots[key]
            refs[key[0]] = f"{region}: eligible; scope spend cap ${_fmt(s['scope_cap_usd'])}"
            if s["ad_limit_id"]:
                refs[s["ad_limit_id"]] = (
                    f"{key[1]} in {region}: ad limit ${_fmt(s['ad_limit_usd'])} "
                    f"effective {s['ad_limit_effective_on']}. {s['ad_limit_reason']}"
                )
    return [EvidenceRef(source_id=k, detail=v) for k, v in refs.items()]


def merge_evidence(auto: list[EvidenceRef], from_model: list[EvidenceRef]) -> list[EvidenceRef]:
    """Code-written refs win; the model's refs add the creative, test and segment citations."""
    seen = {r.source_id for r in auto}
    return auto + [r for r in from_model if r.source_id not in seen]


def constraints_for(card: CaseCard, request: MarketingRequest) -> AllocationConstraints:
    return card.to_constraints(request.as_of)
