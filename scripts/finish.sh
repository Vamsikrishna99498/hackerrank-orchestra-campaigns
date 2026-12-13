#!/usr/bin/env bash
# Everything after the model run: fill the rest by the reference rule, evaluate, usage report, README, package.
set -e
uv run python scripts/finalize_output.py
uv run python scripts/run_eval.py --checkpoint checkpoints/scored_final.jsonl --usage-report
uv run python scripts/update_readme.py
uv run python scripts/package_submission.py
