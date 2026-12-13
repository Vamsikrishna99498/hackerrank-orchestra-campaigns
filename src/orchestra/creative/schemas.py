"""What the vision model returns for one media file, and the cached record around it."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class FrameNote(BaseModel):
    t_ms: int = Field(description="Timestamp of the frame, taken from the list provided")
    scene: str = Field(description="What is shown: people, objects, setting, camera shot")
    on_screen_text: list[str] = Field(default_factory=list, description="Visible text, verbatim")


class VlmDescription(BaseModel):
    summary: str = Field(description="One or two sentences on what the creative shows")
    opening: str = Field(description="What viewers see first (first frame / first seconds)")
    frames: list[FrameNote] = Field(description="One note per provided frame, in time order")
    product_or_offer_first_shown_ms: int | None = Field(
        default=None, description="Earliest provided timestamp where the product or offer shows"
    )
    cta_text: str | None = Field(default=None, description="Call-to-action text if visible")
    claims_and_offers: list[str] = Field(
        default_factory=list, description="Offers, prices, promises or claims, verbatim"
    )
    people_and_objects: list[str] = Field(default_factory=list)
    language: str | None = Field(default=None, description="Language of visible text, if any")


class CreativeRecord(BaseModel):
    media_path: str
    kind: Literal["image", "video"]
    duration_ms: int | None = None
    frame_times_ms: list[int] = Field(default_factory=list)
    model: str
    description: VlmDescription
