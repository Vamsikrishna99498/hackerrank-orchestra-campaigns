from pathlib import Path

import cv2
import numpy as np
import pytest

from orchestra.creative.keyframes import (
    extract_frames,
    format_ts,
    format_window,
    load_image,
    plan_timestamps,
    video_info,
)
from orchestra.creative.media import enumerate_media
from orchestra.creative.schemas import CreativeRecord, VlmDescription
from orchestra.data.repository import Repository

DATASET = Path(__file__).resolve().parents[1] / "dataset"
needs_data = pytest.mark.skipif(not DATASET.exists(), reason="dataset/ not present")


# ---------------------------------------------------------------- pure logic
def test_timestamp_formatting():
    assert format_ts(0) == "00:00" and format_ts(3000) == "00:03" and format_ts(65_400) == "01:05"
    assert format_window(3000, 4000) == "00:03–00:04"


def test_plan_without_segments_is_one_frame_per_second():
    assert plan_timestamps(6000) == [0, 1000, 2000, 3000, 4000, 5000]


def test_plan_respects_cap_bounds_order_and_spacing():
    segs = [(0, 3000), (3000, 4000), (4000, 7800), (7800, 10005), (0, 1247), (1247, 2768)]
    ts = plan_timestamps(10_005, segs, max_frames=8, min_gap_ms=600)
    assert ts == sorted(set(ts)) and ts[0] == 0
    assert len(ts) <= 8 and max(ts) <= 10_005 - 100
    assert all(b - a >= 600 for a, b in zip(ts, ts[1:], strict=False))
    # even with a tight cap, every reported window keeps at least one frame inside it
    assert all(any(s <= x <= e for x in ts) for s, e in segs)


def test_plan_long_video_is_spread_not_bunched_at_the_start():
    ts = plan_timestamps(54_000, max_frames=12)
    assert len(ts) == 12 and max(ts) > 40_000


def test_plan_clamps_segments_past_the_end():
    assert max(plan_timestamps(5000, [(4000, 9000)])) <= 4900


def test_description_schema_round_trips():
    d = VlmDescription(summary="s", opening="o", frames=[{"t_ms": 0, "scene": "x"}])
    rec = CreativeRecord(media_path="media/a.mp4", kind="video", model="m", description=d)
    assert CreativeRecord.model_validate_json(rec.model_dump_json()) == rec
    assert "opening" in VlmDescription.model_json_schema()["properties"]


# ---------------------------------------------------------- real media files
@needs_data
def test_enumerate_media_covers_every_file_once():
    media = enumerate_media(Repository(DATASET))
    assert len(media) == 88
    assert (
        sum(m.kind == "video" for m in media) == 28 and sum(m.kind == "image" for m in media) == 60
    )
    assert all((DATASET / m.path).exists() for m in media)
    assert len({m.path for m in media}) == len(media)


@needs_data
def test_segment_windows_fit_inside_their_videos():
    repo = Repository(DATASET)
    for path, windows in repo.media_segment_boundaries().items():
        duration = video_info(DATASET / path).duration_ms
        assert all(0 <= s < e <= duration + 500 for s, e in windows), path


@needs_data
def test_extract_frames_returns_small_jpegs_at_requested_times():
    repo = Repository(DATASET)
    path = "media/starbucks/scheduled-pickup-1094349916323568.mp4"
    ts = plan_timestamps(
        video_info(DATASET / path).duration_ms, repo.media_segment_boundaries()[path]
    )
    frames = extract_frames(DATASET / path, ts, max_side=512)
    assert [f.t_ms for f in frames] == ts
    for f in frames:
        assert f.jpeg[:2] == b"\xff\xd8"
        img = cv2.imdecode(np.frombuffer(f.jpeg, np.uint8), cv2.IMREAD_COLOR)
        assert max(img.shape[:2]) <= 512


@needs_data
def test_frames_actually_differ_across_the_video():
    path = DATASET / "media/starbucks/scheduled-pickup-1094349916323568.mp4"
    a, b = extract_frames(path, [0, 3500])
    assert a.jpeg != b.jpeg


@needs_data
def test_load_image_downsizes():
    media = [m for m in enumerate_media(Repository(DATASET)) if m.kind == "image"]
    jpeg = load_image(DATASET / media[0].path, max_side=400)
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert max(img.shape[:2]) <= 400
