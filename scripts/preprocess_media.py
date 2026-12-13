"""Describe media files with the vision model and store the results.

Default is a 2-call trial (one image, one video). Use --all for every file (about 88 calls).
Existing descriptions are skipped unless --force is given.
"""

from __future__ import annotations

import argparse
import sys

from orchestra.config import load_settings
from orchestra.creative.describe import describe_media
from orchestra.creative.media import enumerate_media
from orchestra.creative.store import CreativeStore
from orchestra.data.repository import Repository
from orchestra.llm.factory import build_client
from orchestra.llm.types import LLMUnavailable
from orchestra.llm.usage import UsageLog, summarize

TRIAL_VIDEO_AD = "ad_13"  # Starbucks video from the worked sample (case_01)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="describe every media file")
    ap.add_argument("--force", action="store_true", help="redo files already described")
    ap.add_argument("--store", default="artifacts/creative")
    args = ap.parse_args()

    settings = load_settings()
    repo = Repository(settings.dataset_dir)
    media = enumerate_media(repo)
    if not args.all:
        video = next(m for m in media if TRIAL_VIDEO_AD in m.ad_ids and m.kind == "video")
        image = next(m for m in media if m.kind == "image")
        media = [image, video]
    store = CreativeStore(args.store)
    segments = repo.media_segment_boundaries()
    client = build_client(settings)

    done = 0
    for m in media:
        if store.has(m.path) and not args.force:
            print(f"skip   {m.path}")
            continue
        try:
            record = describe_media(client, settings.dataset_dir, m, segments=segments.get(m.path))
        except LLMUnavailable as exc:
            print(f"STOP (resume later, finished files are saved): {exc}", file=sys.stderr)
            return 2
        store.put(record)
        done += 1
        print(f"done   {m.path}  ({len(record.description.frames)} frame notes)")
    s = summarize(UsageLog(settings.usage_log_path).records())
    print(f"\ndescribed {done} file(s). usage so far: {s['total']} per model: {s['per_model']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
