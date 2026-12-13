"""Output of the evidence-judge node (N4): which outcome snapshot counts for each delivery."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ReportChoice(BaseModel):
    delivery_id: str
    event: str = Field(description="The success event this choice is about")
    chosen_report_id: str | None = Field(
        default=None,
        description="The snapshot that is the signed, final qualifying count; null to keep the "
        "default (latest confirmed snapshot)",
    )
    usable: bool = Field(
        description="False when no snapshot can be used as this delivery's qualifying outcome "
        "(placeholder, planning attribution, partial export, review still open, wrong measure)"
    )
    reason: str = Field(description="One sentence quoting the definition text that decided it")


class JudgeVerdict(BaseModel):
    choices: list[ReportChoice]
    notes: str | None = None
