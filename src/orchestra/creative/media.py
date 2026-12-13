"""Enumerate the media files that ads point to (one ad can list several image files)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from orchestra.data.repository import Repository


class MediaFile(BaseModel):
    path: str  # as stored in ads.media_path, relative to the dataset folder
    kind: Literal["image", "video"]
    ad_ids: list[str]


def enumerate_media(repo: Repository) -> list[MediaFile]:
    by_path: dict[str, list[str]] = {}
    for ad in repo.all_ads():
        for path in str(ad["media_path"]).splitlines():
            path = path.strip()
            if path:
                by_path.setdefault(path, []).append(ad["ad_id"])
    return [
        MediaFile(path=p, kind="video" if Path(p).suffix.lower() == ".mp4" else "image", ad_ids=ids)
        for p, ids in sorted(by_path.items())
    ]
