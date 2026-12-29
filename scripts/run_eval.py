"""Evaluate a finished (or partial) run and write the evaluation and usage reports.

uv run python scripts/run_eval.py --samples --checkpoint checkpoints/samples37.jsonl
uv run python scripts/run_eval.py                      # the 500 scored requests
add --llm-judge [--judge-limit N] for the advisory model-based claim check (costs calls)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from orchestra.config import load_settings
from orchestra.creative.store import CreativeStore
from orchestra.data.repository import Repository
from orchestra.eval.calibrate import calibrate
from orchestra.eval.checks import CaseEval, evaluate_row
from orchestra.eval.report import write_evaluation_md, write_usage_report
from orchestra.run.runner import load_checkpoint
from orchestra.schemas.request import load_requests


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", action="store_true")
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--out-dir", default="evaluation")
    ap.add_argument("--name", default="evaluation.md")
    ap.add_argument("--llm-judge", action="store_true")
    ap.add_argument("--judge-limit", type=int, default=0)
    ap.add_argument("--usage-report", action="store_true", help="also write usage_report.md")
    ap.add_argument("--price-in", type=float, default=None, help="USD per 1M input tokens")
    ap.add_argument("--price-out", type=float, default=None, help="USD per 1M output tokens")
    args = ap.parse_args()

    s = load_settings()
    tag = "samples" if args.samples else "scored"
    base = "sample_marketing_requests.csv" if args.samples else "marketing_requests.csv"
    requests = load_requests(Path(s.dataset_dir) / base)
    ckpt = load_checkpoint(args.checkpoint or f"checkpoints/{tag}.jsonl")
    repo, store = Repository(s.dataset_dir), CreativeStore("artifacts/creative")

    client = None
    if args.llm_judge:
        from orchestra.eval.judge import judge_case
        from orchestra.llm.factory import build_client

        client = build_client(s)

    evals: list[CaseEval] = []
    calibration: list[dict] = []
    answers = (
        pd.read_csv(Path(s.dataset_dir) / "sample_output.csv").set_index("case_id")
        if args.samples
        else None
    )
    judged = 0
    missing: list[str] = []
    for req in requests:
        rec = ckpt.get(req.case_id)
        if rec is None:
            missing.append(req.case_id)
            continue
        ev = evaluate_row(req, rec["row"], repo, meta=rec.get("meta"), store=store)
        if (
            client
            and (not args.judge_limit or judged < args.judge_limit)
            and rec.get("meta", {}).get("asks")
        ):
            ev.checks += judge_case(client, req, rec["row"], rec["meta"])
            judged += 1
        evals.append(ev)
        if answers is not None and req.case_id in answers.index:
            calibration.append(
                calibrate(rec["row"], answers.loc[req.case_id].to_dict() | {"case_id": req.case_id})
            )

    out = Path(args.out_dir) / args.name
    write_evaluation_md(
        evals,
        out,
        title=f"Evaluation: {'worked samples' if args.samples else 'scored requests'}",
        missing=missing,
        calibration=calibration or None,
        judge_used=bool(client),
    )
    c = {v: sum(e.verdict == v for e in evals) for v in ("PASS", "PASS*", "FAIL")}
    print(f"evaluated {len(evals)} case(s): {c}; not run: {len(missing)}; wrote {out}")
    if args.usage_report:
        from orchestra.eval.usage_sections import build_sections, plan_call_profile

        prices = {
            "gemini-3.5-flash-lite": (0.30, 2.50)
        }  # list price; other models: no price applied
        sections = build_sections(s.usage_log_path, len(evals) or 1)
        by_model = sum(1 for r in ckpt.values() if r.get("meta", {}).get("model"))
        profile = plan_call_profile(sections[0][1])
        note = (
            f"Of the {len(evals)} requests, {by_model} were completed by the models (usage below)."
        )
        if by_model < len(evals):
            note += " The rest received the reference-rule plan and used no tokens."
        note += " Cached replays carry the original call's tokens. Average output tokens per planner call: "
        note += (
            "; ".join(f"{m} {avg:,} ({n} calls)" for m, (n, avg) in sorted(profile.items())) + "."
        )
        write_usage_report(
            sections,
            Path(args.out_dir) / "usage_report.md",
            prices=prices,
            note=note,
        )
        print(f"wrote {Path(args.out_dir) / 'usage_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
