"""Build the final output.csv: model-written plans where they exist, the verified reference-rule
reference plan for any case the models did not finish. Writes a merged checkpoint too, so the
evaluator and usage report cover all 500 cases.

  uv run python scripts/finalize_output.py
"""

from __future__ import annotations

import json
from pathlib import Path

from orchestra.config import load_settings
from orchestra.data.repository import Repository
from orchestra.graph.build import deterministic_plan
from orchestra.run.runner import load_checkpoint, write_output_csv
from orchestra.schemas.output import plan_to_row
from orchestra.schemas.request import load_requests


def main() -> int:
    s = load_settings()
    requests = load_requests(Path(s.dataset_dir) / "marketing_requests.csv")
    done = load_checkpoint("checkpoints/scored.jsonl")
    repo = Repository(s.dataset_dir)
    merged = Path("checkpoints/scored_final.jsonl")
    merged.parent.mkdir(parents=True, exist_ok=True)
    filled = 0
    with merged.open("w", encoding="utf-8") as f:
        for r in requests:
            rec = done.get(r.case_id)
            if rec is None:
                plan = deterministic_plan(r, repo, "this case was planned by the reference rule")
                rec = {
                    "case_id": r.case_id,
                    "row": plan_to_row(r.case_id, plan),
                    "meta": {"fallback": True, "model": None, "filled_without_model": True},
                }
                filled += 1
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    n, missing = write_output_csv(merged, [r.case_id for r in requests], "outputs/output.csv")
    print(
        f"wrote outputs/output.csv with {n} rows ({len(missing)} missing). model-written: {len(requests) - filled - sum(1 for r in done.values() if r['meta'].get('fallback'))}, "
        f"reference-rule fill: {filled}, fallback inside model run: {sum(1 for r in done.values() if r['meta'].get('fallback'))}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
