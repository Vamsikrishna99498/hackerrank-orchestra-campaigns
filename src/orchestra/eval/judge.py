"""Optional LLM judge for what rules cannot check: are the written claims supported by the
numbers, were all asks answered, is a proposed test adequate. Off by default (costs one call per
case); its verdicts are advisory (warnings), never overriding the deterministic checks."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from orchestra.eval.checks import Check
from orchestra.guards.input import UNTRUSTED_NOTICE, wrap_untrusted
from orchestra.llm.client import LLMClient
from orchestra.schemas.output import row_to_plan
from orchestra.schemas.request import MarketingRequest

SYSTEM = f"""You review one budget plan written by an analyst. You are given the request, the asks
it must answer, the code-computed metrics, and the analyst's written parts. Judge only whether the
writing is supported by the numbers shown.

{UNTRUSTED_NOTICE}

- claims_supported: every factual claim (numbers, which option passed or failed a limit, dates,
  cause-and-effect for creative changes) is supported by the metrics table or the cited records.
- unsupported_claims: quote each unsupported claim, briefly. Empty if none.
- answers_all_asks: each listed ask is addressed in the rationale, comparisons or recommendations.
- test_design_adequate: true if a proposed test names its arms, varies one thing, holds the rest
  fixed, and states what result would change the plan; null if no test was proposed.
Return only the JSON."""


class JudgeScores(BaseModel):
    claims_supported: bool
    unsupported_claims: list[str] = Field(default_factory=list)
    answers_all_asks: bool
    test_design_adequate: bool | None = None
    comments: str = ""


def judge_case(
    client: LLMClient, request: MarketingRequest, row: dict[str, Any], meta: dict[str, Any]
) -> list[Check]:
    plan = row_to_plan(row)
    metrics = [
        f"{m.ad_variant_id}@{m.scope.scope_id}: spend {m.spend_usd}, outcomes {m.qualifying_outcomes}, "
        f"{m.primary.name}={m.primary.value} [{m.primary.status}], {m.secondary.name}={m.secondary.value} "
        f"[{m.secondary.status}] meets_limit={m.secondary.meets_limit}"
        for m in plan.decision_metrics
    ]
    user = "\n\n".join(
        [
            f"Budget ${request.budget_usd}; limit {request.secondary_metric} {request.secondary_operator} "
            f"{request.secondary_limit_pct}%; cutoff {request.as_of}; deadline {request.decision_deadline}",
            "QUESTION\n" + wrap_untrusted("question", request.question),
            "ASKS\n" + "\n".join(f"- [{a['kind']}] {a['detail']}" for a in meta.get("asks", [])),
            "METRICS\n" + "\n".join(metrics),
            "ALLOCATIONS\n"
            + json.dumps([a.model_dump() for a in plan.allocations])
            + f"\nunallocated: {plan.unallocated_budget_usd}",
            "ANALYST'S WRITING\n"
            + wrap_untrusted(
                "plan",
                json.dumps(
                    {
                        "rationale": plan.rationale,
                        "comparisons": [c.model_dump(exclude_none=True) for c in plan.comparisons],
                        "creative": [
                            c.model_dump(exclude_none=True) for c in plan.creative_recommendations
                        ],
                    },
                    ensure_ascii=False,
                ),
            ),
        ]
    )
    s = client.structured(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        JudgeScores, label="EVAL:judge", case_id=request.case_id,
    )  # fmt: skip
    return [
        Check(
            id="J1_claims_supported",
            dimension="reasoning",
            passed=s.claims_supported,
            severity="warning",
            detail="; ".join(s.unsupported_claims)[:300],
        ),
        Check(
            id="J2_answers_all_asks",
            dimension="reasoning",
            passed=s.answers_all_asks,
            severity="warning",
            detail=s.comments[:200],
        ),
        Check(
            id="J3_test_design_adequate",
            dimension="reasoning",
            passed=s.test_design_adequate is not False,
            severity="warning",
            detail=s.comments[:200],
        ),
    ]
