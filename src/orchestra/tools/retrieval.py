"""Retrieval tools the agent can call: the client's brief, performance, reports, A/B tests and
creative details. Every tool reads through the cutoff-aware repository (so it can only return
evidence visible at the case's as_of) and returns JSON text."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.tools import StructuredTool

from orchestra.creative.store import CreativeStore
from orchestra.data.repository import Repository


def _json(x: Any) -> str:
    return json.dumps(x, ensure_ascii=False, default=str)


def make_tools(repo: Repository, store: CreativeStore | None = None) -> list[StructuredTool]:
    """Tools bound to a repository whose current case (set_case) defines the cutoff."""

    def get_brief() -> str:
        """The campaign brief for the current case: goal, audience, qualifying outcome, budget."""
        return repo.brief(repo.request.campaign_id)  # type: ignore[union-attr]

    def get_scopes() -> str:
        """Approved markets/audiences for the case with eligibility and spend caps."""
        return _json(repo.scopes())

    def query_performance(scope_id: str = "", ad_id: str = "", pooled: bool = True) -> str:
        """Spend, qualifying outcomes, cost per outcome and the secondary-metric result, as
        settled at the cutoff. pooled=true: one row per ad x scope; false: one row per delivery.
        Optionally filter by scope_id and/or ad_id."""
        rows = repo.pooled_metrics() if pooled else repo.delivery_metrics()
        return _json(
            [
                r
                for r in rows
                if (not scope_id or r["scope_id"] == scope_id)
                and (not ad_id or r["ad_id"] == ad_id)
            ]
        )

    def get_reports(delivery_id: str) -> str:
        """Every outcome and secondary-metric snapshot visible at the cutoff for one delivery,
        including measurement definitions, statuses and settle dates."""
        return _json(
            {
                "outcomes": repo.outcome_snapshots(delivery_id),
                "secondary": repo.secondary_snapshots(delivery_id),
            }
        )

    def get_spend_limits() -> str:
        """Eligible (scope, ad) slots with the binding spend limit in effect at the cutoff and any
        announced-but-not-yet-effective limit."""
        return _json(repo.slots())

    def get_ab_test() -> str:
        """Completed A/B comparisons for the case: arms, what changed, what was held fixed, and
        each arm's results."""
        return _json(repo.ab_arms())

    def inspect_creative(ad_id: str) -> str:
        """What viewers saw for one ad: its copy and CTA, a description of each image or the
        timestamped frames of its video, and video-segment engagement (CTA clicks per 100 playbacks)."""
        ad = next((a for a in repo.all_ads() if a["ad_id"] == ad_id), None)
        if ad is None:
            return _json({"error": f"unknown ad {ad_id}"})
        media = []
        for path in str(ad["media_path"]).splitlines():
            rec = store.get(path.strip()) if store else None
            if rec:
                media.append(rec.model_dump(exclude={"frame_times_ms"}))
        return _json(
            {
                "ad": ad,
                "media": media,
                "video_segments": [s for s in repo.video_segments() if s["ad_id"] == ad_id],
            }
        )

    fns = [
        get_brief,
        get_scopes,
        query_performance,
        get_reports,
        get_spend_limits,
        get_ab_test,
        inspect_creative,
    ]
    return [StructuredTool.from_function(f) for f in fns]
