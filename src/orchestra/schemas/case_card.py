"""What the interpret node (N2) reads out of a request: the asks and the rules it contains."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

from orchestra.metrics.allocate import AllocationConstraints, SharedCap

AskKind = Literal[
    "allocate",  # which ads to fund, where, how much
    "benchmark_usability",  # can a past/peer report be used as a benchmark
    "credit_creative_edit",  # can a creative edit be credited for a lift
    "explain_discrepancy",  # why two reports or metrics disagree
    "propose_test",  # design or evaluate an A/B test
    "creative_requirement",  # a creative must contain specific wording/elements
    "tolerable_count",  # largest count that keeps a rate within its limit
    "reservation_order",  # order in which to book placements
    "dimension_breakdown",  # which delivery dimension explains performance
    "pending_revisit",  # what a pending result would need to clear
    "other",
]


class Ask(BaseModel):
    kind: AskKind
    detail: str = Field(description="What exactly is asked, in one sentence")


class AdValue(BaseModel):
    ad_id: str
    value_usd: float = Field(description="Signed contribution per qualifying unit for this ad")
    effective_on: str | None = Field(default=None, description="YYYY-MM-DD when stated")


class SharedCapTerm(BaseModel):
    ad_ids: list[str]
    cap_usd: float
    effective_on: str | None = Field(default=None, description="YYYY-MM-DD when stated")


class TestRequest(BaseModel):
    __test__ = False  # not a pytest class

    requested: bool = False
    draft_question: str | None = Field(default=None, description="The creative question to test")
    per_arm_media_usd: float | None = None
    one_time_fee_usd: float | None = None
    result_needed_by: str | None = Field(default=None, description="YYYY-MM-DD when stated")
    condition: str | None = Field(
        default=None, description="Condition under which a test may be recommended, quoted"
    )


class CaseCard(BaseModel):
    asks: list[Ask]
    min_confirmed_outcomes: int | None = Field(
        default=None, description="Minimum confirmed outcomes required before funding an option"
    )
    max_placements: int | None = Field(default=None, description="e.g. 'use at most one'")
    exclude_ads: list[str] = Field(default_factory=list)
    reservation_order_scope_ids: list[str] = Field(
        default_factory=list, description="scope_ids in the order the question wants them booked"
    )
    ad_values: list[AdValue] = Field(default_factory=list)
    incentive_per_outcome_usd: float | None = None
    shared_caps: list[SharedCapTerm] = Field(default_factory=list)
    reference_delivery_id: str | None = Field(
        default=None, description="A delivery the question names as the reference extract"
    )
    creative_requirements: list[str] = Field(default_factory=list)
    test: TestRequest = Field(default_factory=TestRequest)
    needs_creative_inspection: bool = Field(
        default=False,
        description="True only if the decision depends on what the creative shows or says",
    )
    creative_focus_ad_ids: list[str] = Field(default_factory=list)
    needs_funnel_context: bool = Field(
        default=False,
        description="True if the question compares against clicks, starts, sessions or another "
        "funnel/dashboard number",
    )
    other_rules: list[str] = Field(
        default_factory=list, description="Any other rule in the question, quoted briefly"
    )
    inconsistencies: list[str] = Field(
        default_factory=list,
        description="Anything the question asks for that the data fields cannot answer",
    )

    # ------------------------------------------------------------- resolution
    def resolved_ad_values(self, as_of: date) -> dict[str, float]:
        """Per-ad value in effect at as_of: the latest term whose effective date has arrived."""
        best: dict[str, tuple[str, float]] = {}
        for v in self.ad_values:
            if v.effective_on and v.effective_on > as_of.isoformat():
                continue
            if v.ad_id not in best or (v.effective_on or "") >= best[v.ad_id][0]:
                best[v.ad_id] = (v.effective_on or "", v.value_usd)
        return {ad: val for ad, (_, val) in best.items()}

    def resolved_shared_caps(self, as_of: date) -> list[SharedCap]:
        best: dict[frozenset[str], tuple[str, float]] = {}
        for c in self.shared_caps:
            if c.effective_on and c.effective_on > as_of.isoformat():
                continue
            key = frozenset(c.ad_ids)
            if key not in best or (c.effective_on or "") >= best[key][0]:
                best[key] = (c.effective_on or "", c.cap_usd)
        return [SharedCap(ad_ids=sorted(k), cap_usd=cap) for k, (_, cap) in best.items()]

    def to_constraints(self, as_of: date) -> AllocationConstraints:
        return AllocationConstraints(
            min_confirmed_outcomes=self.min_confirmed_outcomes,
            max_placements=self.max_placements,
            exclude_ads=self.exclude_ads,
            priority_scopes=self.reservation_order_scope_ids,
            shared_caps=self.resolved_shared_caps(as_of),
        )
