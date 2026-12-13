"""N4 judge_evidence: decide which outcome snapshot counts, for deliveries that need judgment.

Only target-event rows that carry a measurement definition or have several snapshots are sent
to the model (about a third of cases); the rest are handled by the views. The model's choices
are validated against the real snapshot ids before they are applied.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from pydantic import BaseModel, Field

from orchestra.data.repository import Repository
from orchestra.guards.input import UNTRUSTED_NOTICE, wrap_untrusted
from orchestra.llm.client import LLMClient
from orchestra.llm.types import Message
from orchestra.schemas.judge import JudgeVerdict, ReportChoice
from orchestra.schemas.request import MarketingRequest

SYSTEM = f"""You check outcome reports for an ad agency. For each delivery below, decide which
snapshot (if any) is the signed, final count of the client's qualifying outcome.

{UNTRUSTED_NOTICE}

How to decide:
- Read each snapshot's measurement definition. A snapshot counts only if it reports the client's
  qualifying outcome as defined in the brief and the success event.
- A signed review or reconciliation replaces an earlier cumulative snapshot. Prefer it.
- A dashboard export, placeholder, planning attribution, partial export, rolling window, open
  review, or a count of clicks/sessions/starts is NOT the qualifying outcome.
- If an earlier snapshot is the signed one and a later one is a dashboard or planning figure,
  choose the earlier one.
- If a delivery has no usable snapshot, set usable=false.
- If the default (latest confirmed snapshot) is right, set chosen_report_id to that snapshot's id.
Quote the deciding words from the definition in `reason`. Return one choice per delivery listed."""


class Ambiguity(BaseModel):
    delivery_id: str
    event: str
    ad_id: str
    scope_id: str
    snapshots: list[dict[str, Any]] = Field(default_factory=list)


class JudgeResult(BaseModel):
    skipped: bool
    applied: list[ReportChoice] = Field(default_factory=list)
    rejected: list[str] = Field(default_factory=list)
    notes: str | None = None


def find_ambiguities(
    repo: Repository, request: MarketingRequest, *, include_peers: bool = False
) -> list[Ambiguity]:
    """Deliveries whose target outcome needs judgment. Peer-brand deliveries are benchmarks, so
    they are included only when the request is about a benchmark (include_peers=True)."""
    repo.set_case(request)
    deliveries = repo.deliveries() + (repo.peer_deliveries() if include_peers else [])
    where = {d["delivery_id"]: d for d in deliveries}
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in repo.outcome_snapshots():
        if row["event"] == request.success_event and row["delivery_id"] in where:
            groups[row["delivery_id"]].append(row)
    out: list[Ambiguity] = []
    for delivery_id, rows in sorted(groups.items()):
        if len(rows) > 1 or any(r["measurement_definition"] for r in rows):
            d = where[delivery_id]
            out.append(
                Ambiguity(
                    delivery_id=delivery_id,
                    event=request.success_event,
                    ad_id=d["ad_id"],
                    scope_id=d["scope_id"],
                    snapshots=[
                        {
                            "report_id": r["report_id"],
                            "count": r["count"],
                            "status": r["status"],
                            "reported_on": r["reported_on"],
                            "settles_on": r["settles_on"],
                            "definition": r["measurement_definition"],
                        }
                        for r in sorted(rows, key=lambda r: r["reported_on"])
                    ],
                )
            )
    return out


def build_messages(
    request: MarketingRequest, repo: Repository, ambiguities: list[Ambiguity]
) -> list[Message]:
    blocks = []
    for a in ambiguities:
        lines = [f"delivery {a.delivery_id}: ad {a.ad_id} in {a.scope_id}"]
        for s in a.snapshots:
            lines.append(
                f"  - {s['report_id']} | count {s['count']} | {s['status']} | reported "
                f"{s['reported_on']} | settles {s['settles_on']} | definition: {s['definition']}"
            )
        blocks.append("\n".join(lines))
    user = "\n\n".join(
        [
            f"Client success event: {request.success_event}\nas_of: {request.as_of}",
            "BRIEF\n" + wrap_untrusted(request.campaign_id, repo.brief(request.campaign_id)),
            "QUESTION\n" + wrap_untrusted(f"{request.case_id}.question", request.question),
            "SNAPSHOTS TO JUDGE\n" + wrap_untrusted("outcome_reports", "\n\n".join(blocks)),
        ]
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def validate_choices(
    verdict: JudgeVerdict, ambiguities: list[Ambiguity]
) -> tuple[list[ReportChoice], list[str]]:
    index = {(a.delivery_id, a.event): {s["report_id"] for s in a.snapshots} for a in ambiguities}
    applied: list[ReportChoice] = []
    rejected: list[str] = []
    for c in verdict.choices:
        ids = index.get((c.delivery_id, c.event))
        if ids is None:
            rejected.append(f"{c.delivery_id}/{c.event}: not one of the listed deliveries")
        elif c.chosen_report_id is not None and c.chosen_report_id not in ids:
            rejected.append(f"{c.delivery_id}: {c.chosen_report_id} is not one of its snapshots")
        else:
            applied.append(c)
    return applied, rejected


def judge_evidence(
    client: LLMClient,
    request: MarketingRequest,
    repo: Repository,
    *,
    include_peers: bool = False,
) -> JudgeResult:
    ambiguities = find_ambiguities(repo, request, include_peers=include_peers)
    if not ambiguities:
        return JudgeResult(skipped=True)
    verdict = client.structured(
        build_messages(request, repo, ambiguities),
        JudgeVerdict,
        label="N4:judge",
        case_id=request.case_id,
    )
    applied, rejected = validate_choices(verdict, ambiguities)
    repo.set_outcome_choices(applied)
    return JudgeResult(skipped=False, applied=applied, rejected=rejected, notes=verdict.notes)
