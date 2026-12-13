"""Describe one media file with the vision model and return a CreativeRecord.

The prompt asks for visual facts only (ad copy and metrics come from the database), so a
description never carries claims the model could not see.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

from orchestra.creative.keyframes import (
    Frame,
    extract_frames,
    format_ts,
    load_image,
    plan_timestamps,
    video_info,
)
from orchestra.creative.media import MediaFile
from orchestra.creative.schemas import CreativeRecord, VlmDescription
from orchestra.llm.client import LLMClient

SYSTEM = (
    "You describe advertising creatives for a media buyer who will decide what to fund or test. "
    "Describe only what is visible in the provided frames. Copy visible text exactly, including "
    "punctuation. Do not guess prices, offers or claims that are not shown. If something is "
    "unclear, say so. Use the timestamps provided for each frame; never invent timestamps."
)


def _image_block(jpeg: bytes) -> dict[str, Any]:
    url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
    return {"type": "image_url", "image_url": {"url": url}}


def _messages(media: MediaFile, frames: list[tuple[int | None, bytes]]) -> list[dict[str, Any]]:
    intro = (
        f"Creative type: {media.kind}. {len(frames)} frame(s) follow, each preceded by its "
        "timestamp in the video. Return one frame note per frame, in time order."
        if media.kind == "video"
        else "Creative type: single image. Return one frame note with t_ms = 0."
    )
    content: list[dict[str, Any]] = [{"type": "text", "text": intro}]
    for t_ms, jpeg in frames:
        if t_ms is not None:
            content.append({"type": "text", "text": f"Frame at t_ms={t_ms} ({format_ts(t_ms)}):"})
        content.append(_image_block(jpeg))
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]


def describe_media(
    client: LLMClient,
    dataset_dir: str | Path,
    media: MediaFile,
    *,
    segments: list[tuple[int, int]] | None = None,
    max_frames: int = 12,
) -> CreativeRecord:
    path = Path(dataset_dir) / media.path
    duration_ms: int | None = None
    times: list[int] = []
    if media.kind == "video":
        duration_ms = video_info(path).duration_ms
        times = plan_timestamps(duration_ms, segments, max_frames=max_frames)
        frames: list[Frame] = extract_frames(path, times)
        payload: list[tuple[int | None, bytes]] = [(f.t_ms, f.jpeg) for f in frames]
    else:
        payload = [(None, load_image(path))]
    description = client.structured(
        _messages(media, payload), VlmDescription, label=f"creative:{media.path}"
    )
    return CreativeRecord(
        media_path=media.path,
        kind=media.kind,
        duration_ms=duration_ms,
        frame_times_ms=times,
        model=client.backend.model_name,
        description=description,
    )
