"""LangGraph assembly: N0 guards -> N2 interpret -> N4 judge -> N7 plan -> N9 write.

A request that fails the input guards skips the model and gets an empty-allocation row.
Node names are prefixed because LangGraph forbids a node named like a state key.
"""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from orchestra.creative.store import CreativeStore
from orchestra.data.repository import Repository
from orchestra.graph.interpret import interpret_case
from orchestra.graph.judge import JudgeResult, judge_evidence
from orchestra.graph.plan import PlanResult, fallback_plan, plan_case
from orchestra.guards.input import GuardIssue, check_request, has_errors, scan_untrusted_text
from orchestra.llm.client import LLMClient
from orchestra.metrics.allocate import baseline_allocation
from orchestra.metrics.decision import build_case_metrics
from orchestra.schemas.case_card import CaseCard
from orchestra.schemas.output import CasePlan, plan_to_row
from orchestra.schemas.request import MarketingRequest


class CaseState(TypedDict, total=False):
    request: MarketingRequest
    issues: list[GuardIssue]
    notes: list[str]
    card: CaseCard
    judge: JudgeResult
    result: PlanResult
    plan: CasePlan
    row: dict[str, Any]
    meta: dict[str, Any]


def empty_plan(request: MarketingRequest, reason: str) -> CasePlan:
    return CasePlan(
        allocations=[],
        unallocated_budget_usd=request.budget_usd,
        decision_metrics=[],
        rationale=f"No spend is recommended: {reason}",
    )


def deterministic_plan(request: MarketingRequest, repo: Repository, reason: str) -> CasePlan:
    """Reference-rule plan with no model involved; used when a case fails unexpectedly."""
    repo.set_case(request)
    metrics = build_case_metrics(request, repo)
    baseline = baseline_allocation(request, metrics, repo.slots())
    return fallback_plan(request, CaseCard(asks=[]), repo, metrics, baseline, reason)


def build_graph(client: LLMClient, repo: Repository, store: CreativeStore | None = None):
    def n0_guards(state: CaseState) -> CaseState:
        req = state["request"]
        issues = check_request(req)
        notes: list[str] = []
        try:
            repo.set_case(req)
            texts = {"question": req.question, "brief": repo.brief(req.campaign_id)}
            for ad in repo.all_ads():
                if ad["campaign_id"] == req.campaign_id:
                    texts[f"{ad['ad_id']}.copy"] = ad["ad_copy"] or ""
            for where, text in texts.items():
                hits = scan_untrusted_text(text)
                if hits:
                    notes.append(f"possible instruction text in {where}: {hits}")
        except KeyError:
            issues.append(
                GuardIssue(level="error", field="campaign_id", message="no brief for this campaign")
            )
        return {"issues": issues, "notes": notes}

    def route_after_guards(state: CaseState) -> str:
        return "n_empty" if has_errors(state["issues"]) else "n2_interpret"

    def n_empty(state: CaseState) -> CaseState:
        req = state["request"]
        why = "; ".join(i.message for i in state["issues"] if i.level == "error")
        return {"plan": empty_plan(req, f"the request failed input checks ({why})")}

    def n2_interpret(state: CaseState) -> CaseState:
        card, notes = interpret_case(client, state["request"], repo)
        return {"card": card, "notes": state.get("notes", []) + notes}

    def n4_judge(state: CaseState) -> CaseState:
        card = state["card"]
        peers = bool(
            card.reference_delivery_id or any(a.kind == "benchmark_usability" for a in card.asks)
        )
        return {"judge": judge_evidence(client, state["request"], repo, include_peers=peers)}

    def n7_plan(state: CaseState) -> CaseState:
        result = plan_case(client, state["request"], state["card"], repo, store)
        return {"result": result, "plan": result.plan}

    def n9_write(state: CaseState) -> CaseState:
        req, plan = state["request"], state["plan"]
        result, judge = state.get("result"), state.get("judge")
        meta = {
            "guard_issues": [i.model_dump() for i in state.get("issues", [])],
            "notes": state.get("notes", []),
            "judge_called": bool(judge and not judge.skipped),
            "judge_rejected": judge.rejected if judge else [],
            "judge_applied": [c.model_dump() for c in judge.applied] if judge else [],
            "attempts": result.attempts if result else 0,
            "fallback": result.fallback if result else False,
            "violations": [v.model_dump() for v in result.violations] if result else [],
            "asks": [a.model_dump() for a in state["card"].asks] if "card" in state else [],
            "card": state["card"].model_dump(mode="json") if "card" in state else None,
        }
        return {"row": plan_to_row(req.case_id, plan), "meta": meta}

    g = StateGraph(CaseState)
    g.add_node("n0_guards", n0_guards)
    g.add_node("n_empty", n_empty)
    g.add_node("n2_interpret", n2_interpret)
    g.add_node("n4_judge", n4_judge)
    g.add_node("n7_plan", n7_plan)
    g.add_node("n9_write", n9_write)
    g.add_edge(START, "n0_guards")
    g.add_conditional_edges("n0_guards", route_after_guards, ["n_empty", "n2_interpret"])
    g.add_edge("n_empty", "n9_write")
    g.add_edge("n2_interpret", "n4_judge")
    g.add_edge("n4_judge", "n7_plan")
    g.add_edge("n7_plan", "n9_write")
    g.add_edge("n9_write", END)
    return g.compile()
