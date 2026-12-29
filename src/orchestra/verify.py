"""N8 verifier: deterministic hard-constraint checks on a finished plan.

The planner LLM may propose anything; nothing that breaks these rules is written out. The same
checks power the evaluator's "decision" layer.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping

from pydantic import BaseModel

from orchestra.data.repository import Repository
from orchestra.metrics.allocate import AllocationConstraints
from orchestra.metrics.decision import build_case_metrics
from orchestra.schemas.output import CasePlan
from orchestra.schemas.request import MarketingRequest

MAX_RATIONALE_CHARS = 3000  # normal rationales run 400-1,100 chars; a runaway loop is far longer
_SELF_TALK = re.compile(r"\?|\bwait\b|\bactually,|\bhmm\b|\blet me\b", re.IGNORECASE)


class Violation(BaseModel):
    code: str
    message: str


def verify_plan(
    request: MarketingRequest,
    plan: CasePlan,
    repo: Repository,
    *,
    min_confirmed_outcomes: int | None = None,
    constraints: AllocationConstraints | None = None,
    value_per_outcome: Mapping[str, float] | float | None = None,
    tol: float = 0.011,
) -> list[Violation]:
    if repo.request is None or repo.request.case_id != request.case_id:
        repo.set_case(request)  # an already-set case keeps the judge's choices
    out: list[Violation] = []
    con = constraints or AllocationConstraints()
    if min_confirmed_outcomes is None:
        min_confirmed_outcomes = con.min_confirmed_outcomes

    def bad(code: str, message: str) -> None:
        out.append(Violation(code=code, message=message))

    # ---- budget arithmetic
    total = sum(a.allocation_usd for a in plan.allocations)
    if plan.unallocated_budget_usd < -tol:
        bad("UNALLOCATED_NEGATIVE", f"unallocated is {plan.unallocated_budget_usd}")
    if abs(total + plan.unallocated_budget_usd - request.budget_usd) > tol:
        bad(
            "BUDGET_SUM",
            f"allocations {total} + unallocated {plan.unallocated_budget_usd} "
            f"!= budget {request.budget_usd}",
        )
    if total > request.budget_usd + tol:
        bad("OVER_BUDGET", f"allocated {total} of {request.budget_usd}")

    # ---- slots: known, eligible, capped, passing
    slots = {(s["scope_id"], s["ad_id"]): s for s in repo.slots()}
    metrics = {
        (m.scope.scope_id, m.ad_variant_id): m
        for m in build_case_metrics(request, repo, value_per_outcome=value_per_outcome)
    }
    seen: Counter[tuple[str, str]] = Counter()
    per_scope: Counter[str] = Counter()
    for a in plan.allocations:
        key = (a.scope.scope_id, a.ad_variant_id)
        seen[key] += 1
        per_scope[a.scope.scope_id] += a.allocation_usd
        label = f"{a.ad_variant_id} in {a.scope.scope_id}"
        if a.allocation_usd <= 0:
            bad("ALLOCATION_NOT_POSITIVE", f"{label}: {a.allocation_usd}")
        slot = slots.get(key)
        if slot is None:
            bad("UNKNOWN_SLOT", f"{label} has no delivery in this case")
            continue
        if slot["eligible"] == 0:
            bad("INELIGIBLE_SCOPE", f"{label}: scope is not eligible")
        if slot["ad_limit_usd"] is not None and a.allocation_usd > slot["ad_limit_usd"] + tol:
            bad("AD_LIMIT", f"{label}: {a.allocation_usd} > ad limit {slot['ad_limit_usd']}")
        if slot["scope_cap_usd"] is not None and a.allocation_usd > slot["scope_cap_usd"] + tol:
            bad("SCOPE_CAP", f"{label}: {a.allocation_usd} > scope cap {slot['scope_cap_usd']}")
        m = metrics.get(key)
        if m is None:
            bad("METRICS_MISSING", f"{label} is funded but has no decision_metrics row")
            continue
        if m.primary.status != "confirmed":
            bad("OUTCOME_NOT_CONFIRMED", f"{label}: primary is {m.primary.status}")
        if m.secondary.meets_limit is not True:
            bad(
                "LIMIT_NOT_MET",
                f"{label}: secondary limit {m.secondary.meets_limit} "
                f"(value {m.secondary.value}, status {m.secondary.status})",
            )
        if (
            min_confirmed_outcomes is not None
            and (m.qualifying_outcomes or 0) < min_confirmed_outcomes
        ):
            bad(
                "MIN_OUTCOMES",
                f"{label}: {m.qualifying_outcomes} confirmed outcomes < {min_confirmed_outcomes}",
            )
    if con.max_placements is not None and len(plan.allocations) > con.max_placements:
        bad("TOO_MANY_PLACEMENTS", f"{len(plan.allocations)} placements > {con.max_placements}")
    for a in plan.allocations:
        if a.ad_variant_id in con.exclude_ads:
            bad("EXCLUDED_AD", f"{a.ad_variant_id} was excluded by the request")
    for cap in con.shared_caps:
        spent = sum(a.allocation_usd for a in plan.allocations if a.ad_variant_id in cap.ad_ids)
        if spent > cap.cap_usd + tol:
            bad("SHARED_CAP", f"{cap.ad_ids}: {spent} allocated > shared cap {cap.cap_usd}")
    for key, n in seen.items():
        if n > 1:
            bad("DUPLICATE_SLOT", f"{key[1]} in {key[0]} allocated {n} times")
    for scope_id, amount in per_scope.items():
        caps = {s["scope_cap_usd"] for (sc, _), s in slots.items() if sc == scope_id}
        cap = next((c for c in caps if c is not None), None)
        if cap is not None and amount > cap + tol:
            bad("SCOPE_TOTAL_CAP", f"{scope_id}: {amount} allocated > scope cap {cap}")

    # ---- the metrics table must be the code-computed one
    given = {(m.scope.scope_id, m.ad_variant_id): m for m in plan.decision_metrics}
    if set(given) != set(metrics):
        missing, extra = sorted(set(metrics) - set(given)), sorted(set(given) - set(metrics))
        bad(
            "METRICS_ROWS",
            f"decision_metrics differ from eligible slots: missing {missing}, extra {extra}",
        )
    for key in set(given) & set(metrics):
        g, e = given[key], metrics[key]
        if (g.secondary.status, g.secondary.meets_limit, g.primary.status) != (
            e.secondary.status,
            e.secondary.meets_limit,
            e.primary.status,
        ) or g.secondary.value != e.secondary.value:
            bad("METRICS_MISMATCH", f"{key[1]} in {key[0]}: statuses or values differ from data")

    # ---- citations
    refs = [r.source_id for r in plan.evidence_refs]
    refs += [c.source_id for c in plan.creative_recommendations if c.source_id]
    for source_id in dict.fromkeys(refs):
        status = repo.source_status(source_id)
        if status != "ok":
            bad("EVIDENCE_" + status.upper(), f"{source_id} cannot be cited ({status})")
    if plan.allocations and not plan.evidence_refs:
        bad("EVIDENCE_EMPTY", "a funded plan must cite its evidence")

    # ---- the written text must be finished prose (no leaked self-talk)
    texts = [("rationale", plan.rationale)]
    texts += [
        (f"comparison {c.comparison_id or c.arms}", c.finding or "") for c in plan.comparisons
    ]
    texts += [("creative reason", c.reason or "") for c in plan.creative_recommendations]
    for where, text in texts:
        if _SELF_TALK.search(text):
            bad("TEXT_ARTIFACT", f"{where} contains unfinished reasoning or a question; rewrite it")

    if len(plan.rationale) > MAX_RATIONALE_CHARS:
        bad(
            "RATIONALE_TOO_LONG",
            f"rationale is {len(plan.rationale):,} characters; rewrite it in under "
            f"{MAX_RATIONALE_CHARS:,} (a few short paragraphs)",
        )

    # ---- completeness of the written parts
    if not plan.rationale.strip():
        bad("RATIONALE_EMPTY", "rationale is empty")
    for c in plan.comparisons:
        if c.status == "proposed" and not c.decision_rule:
            bad("TEST_NO_DECISION_RULE", f"proposed test {c.arms} has no decision_rule")
        if c.status == "analyzed" and not (c.comparison_id and c.finding):
            bad("TEST_NOT_DOCUMENTED", f"analyzed comparison {c.comparison_id} lacks a finding")
    return out
