"""Deterministic case evaluator: Evidence, Reasoning and Decision checks on one output row.

It re-derives everything from the raw data (views, citations, caps) rather than trusting the
agent's own numbers, and shares no code path with the planner's writing step.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from orchestra.creative.store import CreativeStore
from orchestra.data.repository import Repository
from orchestra.metrics.allocate import AllocationConstraints, baseline_allocation
from orchestra.metrics.decision import build_case_metrics
from orchestra.schemas.case_card import CaseCard
from orchestra.schemas.output import CasePlan, row_to_plan
from orchestra.schemas.request import MarketingRequest
from orchestra.verify import Violation, verify_plan

Dimension = Literal["evidence", "reasoning", "decision"]

_DECISION = {
    "BUDGET_SUM", "OVER_BUDGET", "UNALLOCATED_NEGATIVE", "ALLOCATION_NOT_POSITIVE",
    "DUPLICATE_SLOT", "UNKNOWN_SLOT", "INELIGIBLE_SCOPE", "AD_LIMIT", "SCOPE_CAP",
    "SCOPE_TOTAL_CAP", "SHARED_CAP", "EXCLUDED_AD", "TOO_MANY_PLACEMENTS",
    "OUTCOME_NOT_CONFIRMED", "LIMIT_NOT_MET", "MIN_OUTCOMES", "METRICS_MISSING",
}  # fmt: skip
_TS = re.compile(r"(\d{1,2}):(\d{2})(?:\s*[–-]\s*(\d{1,2}):(\d{2}))?")


class Check(BaseModel):
    id: str
    dimension: Dimension
    passed: bool
    severity: Literal["error", "warning"] = "error"
    detail: str = ""


class CaseEval(BaseModel):
    case_id: str
    checks: list[Check]

    def failed(self, dim: Dimension | None = None, severity: str = "error") -> list[Check]:
        return [
            c
            for c in self.checks
            if not c.passed and c.severity == severity and (dim is None or c.dimension == dim)
        ]

    def dimension_verdict(self, dim: Dimension) -> str:
        if self.failed(dim):
            return "FAIL"
        return "PASS*" if self.failed(dim, "warning") else "PASS"

    @property
    def verdict(self) -> str:
        if self.failed():
            return "FAIL"
        return "PASS*" if self.failed(severity="warning") else "PASS"


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower())


def _grounded_text(reference: str, corpus: str) -> bool:
    ref, hay = _norm(reference).split(), _norm(corpus)
    if not ref:
        return False
    if " ".join(ref) in " ".join(hay.split()):
        return True
    return sum(w in hay.split() for w in ref) / len(ref) >= 0.6


def _ms(m: str, s: str) -> int:
    return (int(m) * 60 + int(s)) * 1000


def evaluate_row(
    request: MarketingRequest,
    row: dict[str, Any],
    repo: Repository,
    *,
    meta: dict[str, Any] | None = None,
    store: CreativeStore | None = None,
) -> CaseEval:
    checks: list[Check] = []

    def add(id_: str, dim: Dimension, ok: bool, detail: str = "", sev: str = "error") -> None:
        checks.append(
            Check(id=id_, dimension=dim, passed=ok, severity=sev, detail=detail)  # type: ignore[arg-type]
        )

    try:
        plan: CasePlan = row_to_plan(row)
    except (ValueError, ValidationError) as exc:
        add("D0_row_parses", "decision", False, str(exc)[:200])
        return CaseEval(case_id=request.case_id, checks=checks)
    add("D0_row_parses", "decision", True)

    card = CaseCard.model_validate(meta["card"]) if meta and meta.get("card") else None
    constraints = card.to_constraints(request.as_of) if card else AllocationConstraints()
    values = (card.resolved_ad_values(request.as_of) or None) if card else None
    incentive = card.incentive_per_outcome_usd if card else None

    repo.set_case(request)
    violations: list[Violation] = verify_plan(
        request, plan, repo, constraints=constraints, value_per_outcome=values
    )
    by_group: dict[str, list[Violation]] = {}
    for v in violations:
        group = (
            "decision"
            if v.code in _DECISION
            else "evidence"
            if v.code.startswith("EVIDENCE_")
            else "reasoning"
        )
        by_group.setdefault(group, []).append(v)

    def msgs(codes: set[str] | None = None, prefix: str | None = None) -> list[str]:
        return [
            f"{v.code}: {v.message}"
            for v in violations
            if (codes and v.code in codes) or (prefix and v.code.startswith(prefix))
        ]

    # ------------------------------------------------------------------ DECISION
    m = msgs(
        {
            "BUDGET_SUM",
            "OVER_BUDGET",
            "UNALLOCATED_NEGATIVE",
            "ALLOCATION_NOT_POSITIVE",
            "DUPLICATE_SLOT",
        }
    )
    add("D1_budget_arithmetic", "decision", not m, "; ".join(m))
    m = msgs(
        {
            "UNKNOWN_SLOT",
            "INELIGIBLE_SCOPE",
            "AD_LIMIT",
            "SCOPE_CAP",
            "SCOPE_TOTAL_CAP",
            "SHARED_CAP",
        }
    )
    add("D2_caps_and_eligibility", "decision", not m, "; ".join(m))
    m = msgs(
        {
            "OUTCOME_NOT_CONFIRMED",
            "LIMIT_NOT_MET",
            "MIN_OUTCOMES",
            "EXCLUDED_AD",
            "TOO_MANY_PLACEMENTS",
            "METRICS_MISSING",
        }
    )
    add("D3_limits_and_confirmation", "decision", not m, "; ".join(m))

    metrics = build_case_metrics(
        request, repo, value_per_outcome=values, incentive_per_outcome=incentive
    )
    reference = baseline_allocation(request, metrics, repo.slots(), constraints)
    got = {(a.scope.scope_id, a.ad_variant_id): a.allocation_usd for a in plan.allocations}
    want = {(a.scope.scope_id, a.ad_variant_id): a.allocation_usd for a in reference}
    same = got.keys() == want.keys() and all(abs(got[k] - want[k]) < 0.011 for k in got)
    add(
        "D4_follows_objective", "decision", same,
        "" if same else f"differs from the reference rule: plan {got} vs reference {want}",
        sev="warning",
    )  # fmt: skip

    # ------------------------------------------------------------------ EVIDENCE
    refs = {r.source_id for r in plan.evidence_refs}
    add(
        "E1_cites_the_case", "evidence", request.case_id in refs, "case id not cited", sev="warning"
    )
    m = msgs(prefix="EVIDENCE_")
    add("E2_sources_valid_and_visible", "evidence", not m, "; ".join(m[:4]))
    slots = {(s["scope_id"], s["ad_id"]) for s in repo.slots()}
    delivs = {}
    for d in repo.delivery_metrics():
        delivs.setdefault((d["scope_id"], d["ad_id"]), []).append(d)
    missing = []
    for key in got:
        have = [
            d
            for d in delivs.get(key, [])
            if d["outcome_report_id"] in refs or d["secondary_report_id"] in refs
        ]
        if key in slots and not have:
            missing.append(f"{key[1]}@{key[0]}")
    add(
        "E3_funded_slots_have_report_refs",
        "evidence",
        not missing,
        f"no outcome/secondary report cited for {missing}",
    )
    add(
        "E4_brief_and_scopes_read", "evidence", bool(meta and meta.get("asks")),
        "no interpretation trace in the checkpoint", sev="warning",
    )  # fmt: skip

    # ----------------------------------------------------------------- REASONING
    m = msgs({"METRICS_ROWS", "METRICS_MISMATCH"})
    expected = {(x.scope.scope_id, x.ad_variant_id): x for x in metrics}
    for x in plan.decision_metrics:
        e = expected.get((x.scope.scope_id, x.ad_variant_id))
        if (
            e
            and x.primary.value is not None
            and e.primary.value is not None
            and abs(x.primary.value - e.primary.value) > 0.011
        ):
            m.append(
                f"primary value for {x.ad_variant_id}@{x.scope.scope_id}: {x.primary.value} != recomputed {e.primary.value}"
            )
    judged = bool(meta and meta.get("judge_called"))
    add(
        "R1_metrics_recomputed", "reasoning", not m,
        ("the evidence judge chose a snapshot, which this recomputation cannot see: " if judged and m else "")
        + "; ".join(m[:4]),
        sev="warning" if judged else "error",
    )  # fmt: skip

    arms = {}
    for a in repo.ab_arms():
        arms.setdefault(a["comparison_id"], set()).add(a["arm_id"])
    bad = []
    for c in plan.comparisons:
        if c.status == "analyzed":
            if c.comparison_id not in arms:
                bad.append(f"{c.comparison_id} is not a completed comparison for this case")
            elif not set(c.arms) <= arms[c.comparison_id]:
                bad.append(
                    f"{c.comparison_id}: arms {c.arms} are not its recorded arms {sorted(arms[c.comparison_id])}"
                )
    add("R2_comparisons_grounded", "reasoning", not bad, "; ".join(bad))

    bad = msgs({"TEST_NO_DECISION_RULE", "TEST_NOT_DOCUMENTED"})
    price = card.test.per_arm_media_usd if card else None
    for c in plan.comparisons:
        if c.status != "proposed":
            continue
        if len(c.arms) < 2 or not c.varied or not c.held_fixed:
            bad.append("proposed test needs two arms, what varies and what is held fixed")
        if price is not None:
            fee = card.test.one_time_fee_usd or 0  # type: ignore[union-attr]
            if (
                c.estimated_cost_usd is None
                or abs(c.estimated_cost_usd - (2 * price + fee)) > 0.011
            ):
                bad.append(f"test cost {c.estimated_cost_usd} != 2 x {price} + fee {fee}")
            if c.available_for_test_usd is None or c.fits_budget != (
                c.estimated_cost_usd <= c.available_for_test_usd
            ):
                bad.append("fits_budget is inconsistent with cost and budget left")
            if card.test.result_needed_by and c.fits_deadline is None:  # type: ignore[union-attr]
                bad.append("a result date was given but fits_deadline is missing")
    add("R3_tests_well_formed", "reasoning", not bad, "; ".join(bad[:3]))

    bad = []
    ads = {a["ad_id"]: a for a in repo.all_ads()}
    cited = {r.source_id for r in plan.evidence_refs}
    for rec in plan.creative_recommendations:
        if rec.source_id and rec.source_id not in cited:
            bad.append(f"{rec.source_id} is not in evidence_refs")
        if not rec.reference or rec.ad_variant_id not in ads:
            continue
        ad = ads[rec.ad_variant_id]
        mt = _TS.search(rec.reference)
        records = (
            [store.get(p.strip()) for p in str(ad["media_path"]).splitlines()] if store else []
        )
        records = [r for r in records if r]
        if mt:
            end = _ms(mt.group(3), mt.group(4)) if mt.group(3) else _ms(mt.group(1), mt.group(2))
            dur = max((r.duration_ms or 0 for r in records), default=0)
            if dur and end > dur + 500:
                bad.append(f"{rec.reference} is beyond the video's {dur // 1000}s")
        else:
            corpus = (
                (ad["ad_copy"] or "")
                + " "
                + (ad["cta"] or "")
                + " ".join(
                    f"{r.description.summary} {r.description.opening} "
                    + " ".join(
                        t for f in r.description.frames for t in [f.scene, *f.on_screen_text]
                    )
                    for r in records
                )
            )
            if not _grounded_text(rec.reference, corpus):
                bad.append(
                    f"reference not found in the ad's copy or description: {rec.reference[:60]!r}"
                )
    add("R4_creative_claims_grounded", "reasoning", not bad, "; ".join(bad[:3]), sev="warning")

    m = msgs({"TEXT_ARTIFACT", "RATIONALE_EMPTY", "RATIONALE_TOO_LONG"})
    add("R5_clean_text", "reasoning", not m, "; ".join(m))

    pending = any(d["secondary_status"] == "pending" for ds in delivs.values() for d in ds) or any(
        s["upcoming_limit_id"] for s in repo.slots()
    )
    mentions = re.search(
        r"pending|settle|upcoming|arriv|expected|not yet|late|deadline|after the",
        plan.rationale,
        re.I,
    )
    add(
        "R6_pending_or_upcoming_mentioned",
        "reasoning",
        not pending or bool(mentions),
        "pending or upcoming items exist but the rationale does not mention them",
        sev="warning",
    )
    return CaseEval(case_id=request.case_id, checks=checks)
