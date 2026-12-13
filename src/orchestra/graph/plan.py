"""N7 plan: the planner writes the allocation (starting from the reference), creative ideas, test
designs, extra citations and the rationale. Code owns the metrics table, the unallocated amount,
the test arithmetic and the core evidence refs, and the verifier has the last word."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from orchestra.creative.store import CreativeStore
from orchestra.data.repository import Repository
from orchestra.graph.plan_support import (
    Deviation,
    apply_test_numbers,
    auto_evidence_refs,
    constraints_for,
    deviation_violations,
    merge_evidence,
    test_numbers,
)
from orchestra.guards.input import UNTRUSTED_NOTICE, wrap_untrusted
from orchestra.llm.client import LLMClient
from orchestra.llm.types import Message
from orchestra.metrics import calculators as calc
from orchestra.metrics.allocate import baseline_allocation
from orchestra.metrics.decision import build_case_metrics
from orchestra.schemas.case_card import CaseCard
from orchestra.schemas.output import (
    Allocation,
    CasePlan,
    Comparison,
    CreativeRecommendation,
    DecisionMetricRow,
    EvidenceRef,
    Scope,
)
from orchestra.schemas.request import MarketingRequest
from orchestra.verify import Violation, verify_plan

MAX_RETRIES = 2


def _tidy_numbers(text: str) -> str:
    """110.0 -> 110 (keeps 3.05 and dates intact)."""
    return re.sub(r"(?<![\d.])(\d+)\.0(?!\d)", r"\1", text)


# ------------------------------------------------- the model-facing output (flat, no extras)
class PlannedAllocation(BaseModel):
    ad_variant_id: str
    scope_id: str
    allocation_usd: float


class PlannedRecommendation(BaseModel):
    ad_variant_id: str | None = Field(default=None, description="null for a brand-new idea")
    element: str = Field(description="What part: video opening, headline, image, CTA, ...")
    proposed_change: str
    reference: str | None = Field(
        default=None,
        description="Timestamp window like 00:03–00:04, an image detail, or the exact line of copy",
    )
    reason: str
    source_id: str | None = Field(default=None, description="Record the idea rests on")


class PlannedComparison(BaseModel):
    status: str = Field(description="'analyzed' for a completed test in the data, else 'proposed'")
    comparison_id: str | None = Field(default=None, description="ab-test id; null when proposed")
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: str | None = Field(default=None, description="analyzed: what each arm showed")
    decision_rule: str | None = Field(default=None, description="proposed: what result switches")


class PlannedEvidence(BaseModel):
    source_id: str
    detail: str


class PlannerOutput(BaseModel):
    allocations: list[PlannedAllocation]
    deviations: list[Deviation] = Field(default_factory=list)
    creative_recommendations: list[PlannedRecommendation] = Field(default_factory=list)
    comparisons: list[PlannedComparison] = Field(default_factory=list)
    evidence_refs: list[PlannedEvidence] = Field(default_factory=list)
    rationale: str


SYSTEM = f"""You are the planner for an ad agency's budget review. Decide where a client's next
dollars go, using only the evidence provided. The metrics table and the reference allocation were
computed by code from the settled reports; do not recompute or contradict them.

{UNTRUSTED_NOTICE}

ALLOCATION
- Start from the REFERENCE ALLOCATION. Change it only when a rule stated in the request (the
  RULES section) requires it, and list each change in `deviations` with the rule's exact words.
- Fund only slots whose primary is confirmed and whose secondary limit is met. Never fund a
  pending or failed limit. Respect every cap. Leave unsupported money unallocated.
- allocations lists only funded placements; unallocated money is computed by code.

WRITING
- Write dollar amounts and counts as plain numbers ($110, 8 orders). Use the exact figures in the
  tables (counts, denominators, rates); never restate them from memory.
- For an ask of kind reservation_order (or "which should lead"), give the order from the REFERENCE
  ALLOCATION, best first, and justify it with the objective (for example net value per dollar of
  spend), unless the request itself dictates an order.
- For a tolerable_count ask, use the LIMIT HEADROOM figures in the slot notes.
- Write finished prose only: no questions, no self-corrections, no "wait" or "actually".
- If the question describes an ad by its numbers ("the creative with the most fulfilled units",
  "the cheapest", "the apparent winner"), find that ad in the table by that measure, whether or
  not it was funded, and say what happened to it (for example that it failed the limit, with its
  numbers).
- When the best option on the primary metric was not funded, say why in the rationale (it missed
  the limit, its result is pending, or a cap blocked it), with its numbers.
- rationale: 2-5 plain sentences. Lead with the decision, then why (objective, limit, caps),
  then anything pending or upcoming with its date compared to the decision deadline, then what
  would change the plan. Answer every ask in ASKS, each in a clause.
- creative_recommendations: only if the decision or an ask calls for creative advice. Cite the
  timestamp window, the image detail or the exact line of copy in `reference`, and the record in
  `source_id`. Credit a specific element for a result only when a comparison isolates it; when
  several things differ, compare whole ads. For language, check both the copy language and the
  audience language setting. Use peer results only if goal, audience and window are comparable.
- comparisons: 'analyzed' for a completed test: use its comparison id and its arm ids exactly as
  in the table (arm_01, arm_02), say what varied, and give each arm's primary and secondary
  result, which arms meet the limit, and what is pending. 'proposed' for a test the request or the
  evidence calls for: give each arm a short descriptive name in words (for example "current
  opening" and "phone shot first"; never arm_01 or arm_02, which belong to completed tests), the ONE thing that varies, everything held fixed (audience, placement,
  offer, copy, CTA, budget per arm), and a decision_rule that names the primary and secondary
  results that would switch the plan and says it applies after both arms settle. Code fills in
  test costs and timing; do not invent numbers for them.
- When a test changes copy, always add a creative recommendation whose `reference` quotes the exact
  current line of copy and whose `proposed_change` gives the replacement wording; use the ad id
  as source_id. When a video is involved, a window with a much higher CTA per 100 playbacks than
  the opening shows what moves viewers: propose opening with what is shown in that window, cite
  the window (for example 00:03–00:04) and use the video-segment id as source_id.
- evidence_refs: add citations only for things the code did not already cite: video segments,
  A/B tests, creatives (use the ad id), peers. Use only ids that appear in the context.
Return only the JSON."""


# ------------------------------------------------------------------------ context text
def _slot_line(
    m: DecisionMetricRow,
    slot: dict[str, Any],
    rows: list[dict[str, Any]],
    scopes: dict[str, dict],
    request: MarketingRequest,
) -> str:
    region = scopes[m.scope.scope_id]["region"]
    prim = f"{m.primary.name} {m.primary.value} {m.primary.unit} [{m.primary.status}]" + (
        f", net/$ {calc.net_value_per_dollar(m.primary.value, m.spend_usd)}"
        if request.objective == "net_value"
        else ""
    )
    sec = (
        f"{m.secondary.name} {m.secondary.value}% [{m.secondary.status}] "
        f"meets_limit={m.secondary.meets_limit}"
    )
    caps = f"scope cap {slot['scope_cap_usd']}, ad limit {slot['ad_limit_usd']}"
    if slot["ad_limit_id"]:
        caps += f" ({slot['ad_limit_id']}, effective {slot['ad_limit_effective_on']}: {slot['ad_limit_reason']})"
    notes = []
    for d in rows:
        if d["secondary_status"] == "pending":
            when = calc.timing_vs_deadline(d["secondary_settles_on"], request.decision_deadline)
            notes.append(
                f"secondary for {d['delivery_id']} settles {d['secondary_settles_on']} ({when})"
            )
        if d["outcome_snapshots"] > 1:
            notes.append(f"{d['delivery_id']} has {d['outcome_snapshots']} outcome snapshots")
        den = d["secondary_denominator"]
        if den:
            bound = calc.limit_boundary_count(
                int(den), request.secondary_operator, request.secondary_limit_pct
            )
            word = "at most" if request.secondary_operator == "<=" else "at least"
            notes.append(
                f"LIMIT HEADROOM {d['delivery_id']}: {d['secondary_numerator']} of {int(den)} "
                f"reviewed; the limit allows {word} {bound}"
            )
    if slot["upcoming_limit_id"]:
        when = calc.timing_vs_deadline(
            slot["upcoming_limit_effective_on"], request.decision_deadline
        )
        notes.append(
            f"upcoming limit {slot['upcoming_limit_id']}: ${slot['upcoming_limit_usd']} effective "
            f"{slot['upcoming_limit_effective_on']} ({when}): {slot['upcoming_limit_reason']}"
        )
    ids = "; ".join(
        f"{d['delivery_id']}, {d['outcome_report_id']}, {d['secondary_report_id']}" for d in rows
    )
    return (
        f"{m.ad_variant_id} @ {m.scope.scope_id} ({region}) | spend {m.spend_usd} | outcomes "
        f"{m.qualifying_outcomes} | {prim} | {sec} | {caps}"
        + (f" | NOTES: {' / '.join(notes)}" if notes else "")
        + f" | ids: {ids}"
    )


def _rules_text(card: CaseCard, request: MarketingRequest) -> str:
    rules = []
    if card.min_confirmed_outcomes is not None:
        rules.append(f"minimum confirmed outcomes to fund an option: {card.min_confirmed_outcomes}")
    if card.max_placements is not None:
        rules.append(f"at most {card.max_placements} placement(s)")
    if card.exclude_ads:
        rules.append(f"exclude ads: {card.exclude_ads}")
    if card.reservation_order_scope_ids:
        rules.append(f"book scopes in this order: {card.reservation_order_scope_ids}")
    for c in card.resolved_shared_caps(request.as_of):
        rules.append(f"shared cap across {c.ad_ids}: ${c.cap_usd} total")
    for r in card.creative_requirements:
        rules.append(f"creative requirement: {r}")
    rules += card.other_rules
    return "\n".join(f"- {r}" for r in rules) or "- (none stated)"


def _ab_text(repo: Repository) -> str:
    arms = repo.ab_arms()
    if not arms:
        return ""
    lines = []
    for a in arms:
        lines.append(
            f"{a['comparison_id']} {a['arm_id']} | {a['delivery_id']} | {a['ad_id']} @ {a['scope_id']} "
            f"| spend {a['spend_usd']} | outcomes {a['outcome_count']} | cost/outcome "
            f"{calc.cost_per_outcome(a['spend_usd'], a['outcome_count'])} [{a['outcome_status']}] | "
            f"secondary {calc.rate_pct(a['secondary_numerator'], a['secondary_denominator'])}% "
            f"[{a['secondary_status']}] | changed: {a['changed_element']} | held fixed: {a['held_fixed']}"
        )
    return "COMPLETED A/B COMPARISONS\n" + wrap_untrusted("ab_tests", "\n".join(lines))


def _creative_text(
    request: MarketingRequest,
    card: CaseCard,
    repo: Repository,
    store: CreativeStore | None,
    candidate_ads: list[str],
) -> str:
    if not (
        card.needs_creative_inspection
        or card.test.requested
        or any(
            a.kind in ("propose_test", "credit_creative_edit", "creative_requirement")
            for a in card.asks
        )
    ):
        return ""
    ad_ids = (card.creative_focus_ad_ids or candidate_ads)[:6]
    by_id = {a["ad_id"]: a for a in repo.all_ads()}
    parts = []
    for ad_id in ad_ids:
        ad = by_id.get(ad_id)
        if not ad:
            continue
        lines = [f"{ad_id}: copy={ad['ad_copy']!r} cta={ad['cta']!r} media={ad['media_path']!r}"]
        for path in str(ad["media_path"]).splitlines():
            rec = store.get(path.strip()) if store else None
            if rec is None:
                continue
            d = rec.description
            lines.append(f"  [{rec.kind}] {d.summary} | opening: {d.opening} | cta: {d.cta_text}")
            for f in d.frames[:12]:
                text = "; ".join(f.on_screen_text)[:110]
                lines.append(
                    f"    t={f.t_ms // 1000 // 60:02d}:{f.t_ms // 1000 % 60:02d} text=[{text}] scene={f.scene[:90]}"
                )
        frames = []
        for path in str(ad["media_path"]).splitlines():
            rec = store.get(path.strip()) if store else None
            if rec is not None and rec.kind == "video":
                frames = rec.description.frames
        for s in repo.video_segments():
            if s["ad_id"] == ad_id:
                shown = "; ".join(
                    "[" + ", ".join(f.on_screen_text)[:60] + "]"
                    for f in frames
                    if s["segment_start_ms"] <= f.t_ms < s["segment_end_ms"] and f.on_screen_text
                )
                lines.append(
                    f"    segment {s['segment_report_id']} {s['window_label']} ({s['delivery_id']}): "
                    f"playbacks {s['playbacks_at_start']}->{s['playbacks_at_end']}, "
                    f"cta_clicks {s['cta_clicks']}, cta/100 playbacks {s['cta_per_100_playbacks']}"
                    + (f", on screen: {shown}" if shown else "")
                )
        parts.append("\n".join(lines))
    return "CREATIVES (descriptions of what viewers saw)\n" + wrap_untrusted(
        "creatives", "\n".join(parts)
    )


def _peer_text(card: CaseCard, repo: Repository) -> str:
    if not (card.reference_delivery_id or any(a.kind == "benchmark_usability" for a in card.asks)):
        return ""
    lines = []
    for d in repo.peer_deliveries()[:8]:
        outs = [
            f"{o['event']}={o['count']} [{o['status']}] {o['measurement_definition'] or ''}"
            for o in repo.outcome_snapshots(d["delivery_id"])
        ]
        lines.append(
            f"{d['delivery_id']} | {d['brand']} ad {d['ad_id']} | {d['region']} | {d['audience']} | "
            f"{d['platform']} | {d['delivery_date']} | spend {d['spend_usd']} | " + " ; ".join(outs)
        )
    ref = (
        f"Reference extract named in the request: {card.reference_delivery_id}\n"
        if card.reference_delivery_id
        else ""
    )
    return "PEER / REFERENCE DELIVERIES\n" + ref + wrap_untrusted("peers", "\n".join(lines))


def _funnel_text(card: CaseCard, request: MarketingRequest, repo: Repository) -> str:
    if not card.needs_funnel_context:
        return ""
    lines = []
    for d in repo.deliveries():
        lines.append(
            f"{d['delivery_id']} | {d['ad_id']} @ {d['scope_id']} | {d['delivery_date']} | impressions "
            f"{d['impressions']} clicks {d['clicks']} interactions {d['interactions']} video_starts {d['video_starts']}"
        )
        for o in repo.outcome_snapshots(d["delivery_id"]):
            if o["event"] != request.success_event:
                lines.append(
                    f"    {o['report_id']} {o['event']}={o['count']} [{o['status']}] {o['measurement_definition'] or ''}"
                )
    return "FUNNEL / DASHBOARD NUMBERS\n" + wrap_untrusted("funnel", "\n".join(lines))


def build_context(
    request: MarketingRequest,
    card: CaseCard,
    repo: Repository,
    metrics: list[DecisionMetricRow],
    baseline: list[Allocation],
    store: CreativeStore | None,
) -> str:
    scopes = {s["scope_id"]: s for s in repo.scopes()}
    slots = {(s["scope_id"], s["ad_id"]): s for s in repo.slots()}
    by_slot: dict[tuple[str, str], list[dict]] = {}
    for d in repo.delivery_metrics():
        by_slot.setdefault((d["scope_id"], d["ad_id"]), []).append(d)
    scope_lines = [
        "scope_id | region | audience | platform | device | language | age | eligible | cap"
    ]
    scope_lines += [
        f"{s['scope_id']} | {s['region']} | {s['audience']} | {s['platform']} | {s['device']}/{s['os']} | "
        f"{s['language']} | {s['age_band']} | {s['eligible']} | {s['max_spend_usd']}"
        for s in scopes.values()
    ]
    used = sum(a.allocation_usd for a in baseline)
    tn = test_numbers(request, card, used, repo)
    sections = [
        f"CASE {request.case_id}: budget ${request.budget_usd}; objective {request.objective}; success "
        f"event {request.success_event}; limit {request.secondary_metric} {request.secondary_operator} "
        f"{request.secondary_limit_pct}%; evidence cutoff {request.as_of}; decision deadline "
        f"{request.decision_deadline}",
        "QUESTION\n" + wrap_untrusted(f"{request.case_id}.question", request.question),
        "ASKS\n" + "\n".join(f"- [{a.kind}] {a.detail}" for a in card.asks),
        "RULES FROM THE REQUEST\n" + _rules_text(card, request),
        "SCOPES (approved markets and audiences)\n" + "\n".join(scope_lines),
        "ELIGIBLE SLOTS (code-computed from settled reports)\n"
        + "\n".join(
            _slot_line(
                m,
                slots[(m.scope.scope_id, m.ad_variant_id)],
                by_slot.get((m.scope.scope_id, m.ad_variant_id), []),
                scopes,
                request,
            )
            for m in metrics
        ),
        "REFERENCE ALLOCATION (in booking order, best first)\n"
        + (
            "\n".join(
                f"{a.ad_variant_id} @ {a.scope.scope_id}: ${a.allocation_usd}" for a in baseline
            )
            or "(none: nothing qualifies)"
        )
        + f"\nunallocated: ${round(request.budget_usd - used, 2)}",
    ]
    if tn:
        sections.append("TEST ARITHMETIC (code)\n" + tn.model_dump_json(exclude_none=True))
    if card.test.requested or card.test.draft_question or card.test.condition:
        sections.append(
            "TEST REQUEST\n" + wrap_untrusted("test", card.test.model_dump_json(exclude_none=True))
        )
    ineligible = sorted({(s["scope_id"], s["ad_id"]) for s in slots.values() if s["eligible"] == 0})
    if ineligible:
        sections.append(
            "INELIGIBLE (not fundable): "
            + ", ".join(f"{a} @ {s} ({scopes[s]['region']})" for s, a in ineligible)
        )
    candidates = sorted({m.ad_variant_id for m in metrics})
    for extra in (
        _ab_text(repo),
        _creative_text(request, card, repo, store, candidates),
        _peer_text(card, repo),
        _funnel_text(card, request, repo),
    ):
        if extra:
            sections.append(extra)
    return _tidy_numbers("\n\n".join(sections))


# ------------------------------------------------------------------- the planner node
class PlanResult(BaseModel):
    plan: CasePlan
    violations: list[Violation] = Field(default_factory=list)
    attempts: int
    fallback: bool = False


def assemble(
    request: MarketingRequest,
    card: CaseCard,
    repo: Repository,
    out: PlannerOutput,
    metrics: list[DecisionMetricRow],
) -> CasePlan:
    allocations = [
        Allocation(
            ad_variant_id=a.ad_variant_id,
            scope=Scope(scope_id=a.scope_id),
            allocation_usd=a.allocation_usd,
        )
        for a in out.allocations
    ]
    total = sum(a.allocation_usd for a in allocations)
    comparisons = [
        Comparison(
            **c.model_dump(exclude={"status"}),
            status="analyzed" if c.status == "analyzed" else "proposed",
        )
        for c in out.comparisons
    ]
    apply_test_numbers(comparisons, test_numbers(request, card, total, repo))
    auto = auto_evidence_refs(request, metrics, allocations, repo)
    return CasePlan(
        allocations=allocations,
        unallocated_budget_usd=round(request.budget_usd - total, 2),
        decision_metrics=metrics,
        creative_recommendations=[
            CreativeRecommendation(**r.model_dump()) for r in out.creative_recommendations
        ],
        comparisons=comparisons,
        evidence_refs=merge_evidence(
            auto, [EvidenceRef(**e.model_dump()) for e in out.evidence_refs]
        ),
        rationale=out.rationale,
    )


def fallback_plan(
    request: MarketingRequest,
    card: CaseCard,
    repo: Repository,
    metrics: list[DecisionMetricRow],
    baseline: list[Allocation],
    reason: str,
) -> CasePlan:
    total = sum(a.allocation_usd for a in baseline)
    funded = ", ".join(
        f"{a.ad_variant_id} in {a.scope.scope_id} (${a.allocation_usd:g})" for a in baseline
    )
    text = (
        f"Fund {funded} under the reference rule: confirmed results that meet the "
        f"{request.secondary_metric} limit, up to their caps. "
        if baseline
        else "No slot has a confirmed result that meets the secondary limit, so the budget stays unallocated. "
    )
    return CasePlan(
        allocations=baseline,
        unallocated_budget_usd=round(request.budget_usd - total, 2),
        decision_metrics=metrics,
        evidence_refs=auto_evidence_refs(request, metrics, baseline, repo),
        rationale=text + f"Narrative analysis was not completed ({reason}).",
    )


def plan_case(
    client: LLMClient,
    request: MarketingRequest,
    card: CaseCard,
    repo: Repository,
    store: CreativeStore | None = None,
) -> PlanResult:
    values = card.resolved_ad_values(request.as_of) or None
    constraints = constraints_for(card, request)
    metrics = build_case_metrics(
        request,
        repo,
        value_per_outcome=values,
        incentive_per_outcome=card.incentive_per_outcome_usd,
    )
    baseline = baseline_allocation(request, metrics, repo.slots(), constraints)
    context = build_context(request, card, repo, metrics, baseline, store)
    messages: list[Message] = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": context},
    ]
    violations: list[Violation] = []
    for attempt in range(1, MAX_RETRIES + 2):
        out = client.structured(messages, PlannerOutput, label="N7:plan", case_id=request.case_id)
        plan = assemble(request, card, repo, out, metrics)
        violations = verify_plan(
            request, plan, repo, constraints=constraints, value_per_outcome=values
        )
        violations += [
            Violation(code="DEVIATION", message=m)
            for m in deviation_violations(plan.allocations, baseline, out.deviations, card)
        ]
        if not violations:
            return PlanResult(plan=plan, attempts=attempt)
        messages = messages + [
            {"role": "assistant", "content": out.model_dump_json()},
            {
                "role": "user",
                "content": "Your plan broke these rules. Fix them and return the full JSON again:\n"
                + "\n".join(f"- {v.code}: {v.message}" for v in violations),
            },
        ]
    plan = fallback_plan(
        request, card, repo, metrics, baseline, "the planner's plan failed verification"
    )
    return PlanResult(plan=plan, violations=violations, attempts=MAX_RETRIES + 1, fallback=True)
