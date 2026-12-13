"""N2 interpret_case: read the request, brief, scopes and ads; return a validated CaseCard."""

from __future__ import annotations

from orchestra.data.repository import Repository
from orchestra.guards.input import UNTRUSTED_NOTICE, wrap_untrusted
from orchestra.llm.client import LLMClient
from orchestra.llm.types import Message
from orchestra.schemas.case_card import CaseCard
from orchestra.schemas.request import MarketingRequest

SYSTEM = f"""You read one marketing-budget request for an ad agency and extract exactly what it
asks for and every rule it states. You do not decide anything and you do not analyse results.

{UNTRUSTED_NOTICE}

Rules for the card:
- asks: one entry per distinct thing the question wants answered; pick the closest kind.
- Copy numbers and dates exactly as written. Use ISO dates (YYYY-MM-DD). When the question lists
  the same term at several dates (for example a cap or contribution that was "published and
  effective on" two different dates), return EVERY dated term; code picks the one in effect.
- Map place names ("Northeast", "Midwest", "Chicago") to scope_ids using the scope table only.
- Rules versus asks. min_confirmed_outcomes, max_placements, exclude_ads and
  reservation_order_scope_ids are RULES: fill them only when the question states them as an
  instruction ("use at most one", "reserve New York City and Chicago first", "require at least 9
  confirmed outcomes"). When the question asks YOU to work something out ("give the buyer the
  order in which to reserve", "which should lead") it is an ask, not a rule: add it to asks and
  leave the rule field empty. The order places are merely mentioned in is NOT an instruction.
- Use only ad_ids and scope_ids that appear in the tables provided. Never invent ids.
- needs_creative_inspection is true only if the decision depends on what an ad shows or says
  (wording requirements, creative edits, openings, placement approval of copy).
- needs_funnel_context is true only if the question compares against clicks, starts, sessions or
  another dashboard or funnel number.
- inconsistencies: anything the question asks for that the tables could not answer.
Return only the JSON card."""


def _scope_table(repo: Repository) -> str:
    lines = ["scope_id | region | country | audience | platform | eligible | spend cap USD"]
    for s in repo.scopes():
        lines.append(
            f"{s['scope_id']} | {s['region']} | {s['country']} | {s['audience']} | "
            f"{s['platform']} | {s['eligible']} | {s['max_spend_usd']}"
        )
    return "\n".join(lines)


def _ad_table(repo: Repository) -> str:
    seen: dict[str, dict] = {}
    for d in repo.deliveries() + repo.peer_deliveries():
        seen.setdefault(d["ad_id"], d)
    lines = ["ad_id | source | cta | copy"]
    for ad_id, d in sorted(seen.items()):
        copy = (d["ad_copy"] or "")[:160].replace("\n", " ")
        lines.append(f"{ad_id} | {d['ad_source']} | {d['cta']} | {copy}")
    return "\n".join(lines)


def build_messages(request: MarketingRequest, repo: Repository) -> list[Message]:
    repo.set_case(request)
    user = "\n\n".join(
        [
            f"case_id: {request.case_id}\nbudget_usd: {request.budget_usd}\n"
            f"objective: {request.objective}\nsuccess_event: {request.success_event}\n"
            f"secondary: {request.secondary_metric} {request.secondary_operator} "
            f"{request.secondary_limit_pct}%\nas_of: {request.as_of}\n"
            f"decision_deadline: {request.decision_deadline}\n"
            f"outcome_value_usd column: {request.outcome_value_usd}\n"
            f"incentive_cost_usd column: {request.incentive_cost_usd}",
            "QUESTION\n" + wrap_untrusted(f"{request.case_id}.question", request.question),
            "BRIEF\n" + wrap_untrusted(request.campaign_id, repo.brief(request.campaign_id)),
            "SCOPES\n" + _scope_table(repo),
            "ADS\n" + wrap_untrusted("ads", _ad_table(repo)),
        ]
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def sanitize_card(card: CaseCard, repo: Repository) -> tuple[CaseCard, list[str]]:
    """Drop anything that points at an id outside this case; report what was dropped."""
    notes: list[str] = []
    scope_ids = {s["scope_id"] for s in repo.scopes()}
    ad_ids = {d["ad_id"] for d in repo.deliveries() + repo.peer_deliveries()}

    def keep(items: list[str], valid: set[str], what: str) -> list[str]:
        out = [i for i in items if i in valid]
        if len(out) != len(items):
            notes.append(f"dropped unknown {what}: {sorted(set(items) - valid)}")
        return out

    card = card.model_copy(deep=True)
    card.reservation_order_scope_ids = keep(
        card.reservation_order_scope_ids, scope_ids, "scope ids"
    )
    card.exclude_ads = keep(card.exclude_ads, ad_ids, "excluded ads")
    card.creative_focus_ad_ids = keep(card.creative_focus_ad_ids, ad_ids, "focus ads")
    card.ad_values = [v for v in card.ad_values if v.ad_id in ad_ids]
    for cap in card.shared_caps:
        cap.ad_ids = keep(cap.ad_ids, ad_ids, "shared-cap ads")
    card.shared_caps = [c for c in card.shared_caps if c.ad_ids]
    if card.reference_delivery_id and repo.source_status(card.reference_delivery_id) != "ok":
        notes.append(f"reference delivery {card.reference_delivery_id} is not usable here")
        card.reference_delivery_id = None
    return card, notes


def interpret_case(
    client: LLMClient, request: MarketingRequest, repo: Repository
) -> tuple[CaseCard, list[str]]:
    card = client.structured(
        build_messages(request, repo), CaseCard, label="N2:interpret", case_id=request.case_id
    )
    return sanitize_card(card, repo)
