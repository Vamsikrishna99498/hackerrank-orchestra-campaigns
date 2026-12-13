"""Pick and extract keyframes. Local only: no model calls happen here."""

from __future__ import annotations

from pathlib import Path

import cv2
from pydantic import BaseModel


class VideoInfo(BaseModel):
    duration_ms: int
    fps: float
    width: int
    height: int


class Frame(BaseModel):
    t_ms: int
    jpeg: bytes

    @property
    def label(self) -> str:
        return format_ts(self.t_ms)


def format_ts(ms: int) -> str:
    """mm:ss, the format used when citing a moment ("00:03")."""
    s = ms // 1000
    return f"{s // 60:02d}:{s % 60:02d}"


def format_window(start_ms: int, end_ms: int) -> str:
    return f"{format_ts(start_ms)}–{format_ts(end_ms)}"


def video_info(path: str | Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not fps or not count:
            raise ValueError(f"cannot read video: {path}")
        return VideoInfo(
            duration_ms=round(count / fps * 1000),
            fps=fps,
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
    finally:
        cap.release()


def plan_timestamps(
    duration_ms: int,
    segments: list[tuple[int, int]] | None = None,
    *,
    step_ms: int = 1000,
    max_frames: int = 12,
    min_gap_ms: int = 600,
) -> list[int]:
    """Frames to show the model. The first frame and the start and middle of every reported
    segment are always wanted (they are the moments the metrics talk about); regular steps
    fill the remaining room. Timestamps are clamped inside the video."""
    last = max(duration_ms - 100, 0)

    def clamp(t: int) -> int:
        return min(max(t, 0), last)

    wanted = {0}
    for start, end in segments or []:
        wanted.update({clamp(start), clamp((start + end) // 2)})
    wanted = {clamp(t) for t in wanted}
    must = _thin(_spaced(sorted(wanted), min_gap_ms), max_frames, keep_first=True)

    room = max_frames - len(must)
    fill = [clamp(t) for t in range(0, duration_ms, step_ms)]
    candidates = sorted({t for t in fill if all(abs(t - m) >= min_gap_ms for m in must)})
    return sorted(set(must) | set(_thin(candidates, room)))


def _spaced(values: list[int], min_gap_ms: int) -> list[int]:
    """Drop values closer than min_gap_ms to the previously kept one (input sorted)."""
    kept: list[int] = []
    for v in values:
        if not kept or v - kept[-1] >= min_gap_ms:
            kept.append(v)
    return kept


def _thin(values: list[int], n: int, *, keep_first: bool = False) -> list[int]:
    """At most n values spread evenly across the list (first one kept when asked)."""
    if n <= 0:
        return []
    if len(values) <= n:
        return list(values)
    idx = {round(i * (len(values) - 1) / (n - 1)) for i in range(n)} if n > 1 else {0}
    if keep_first:
        idx.add(0)
    return [values[i] for i in sorted(idx)][:n]


def _resize(img, max_side: int):
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1:
        return img
    return cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def _encode(img, quality: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("jpeg encoding failed")
    return buf.tobytes()


def extract_frames(
    path: str | Path, timestamps_ms: list[int], *, max_side: int = 768, quality: int = 80
) -> list[Frame]:
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames: list[Frame] = []
        for t in timestamps_ms:
            cap.set(cv2.CAP_PROP_POS_FRAMES, round(t * fps / 1000))
            ok, img = cap.read()
            if not ok:
                raise ValueError(f"cannot read frame at {t} ms from {path}")
            frames.append(Frame(t_ms=t, jpeg=_encode(_resize(img, max_side), quality)))
        return frames
    finally:
        cap.release()


def load_image(path: str | Path, *, max_side: int = 1024, quality: int = 85) -> bytes:
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"cannot read image: {path}")
    return _encode(_resize(img, max_side), quality)
