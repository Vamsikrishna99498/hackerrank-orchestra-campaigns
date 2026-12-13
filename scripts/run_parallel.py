"""Run many cases in parallel across several models.

uv run python scripts/run_parallel.py --probe
uv run python scripts/run_parallel.py --models gemini-3.5-flash-lite:12:3,gemini-3.5-flash:10:2 --minutes 18
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from orchestra.config import load_settings
from orchestra.creative.store import CreativeStore
from orchestra.data.repository import Repository
from orchestra.graph.build import build_graph
from orchestra.llm.factory import build_client
from orchestra.llm.usage import UsageLog, summarize
from orchestra.run.parallel import WorkerSpec, run_parallel
from orchestra.run.runner import load_checkpoint
from orchestra.schemas.request import load_requests

CANDIDATES = [
    "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.5-flash-lite",
    "gemini-3.5-flash", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
]  # fmt: skip


def probe(settings) -> None:
    """One tiny call per candidate model, in parallel: which work, and how fast."""
    import concurrent.futures as cf

    def one(model: str) -> str:
        t = time.time()
        try:
            c = build_client(
                settings.model_copy(
                    update={"llm_model": model, "llm_max_retries": 0, "llm_requests_per_minute": 0}
                )
            )
            c.text([{"role": "user", "content": "Reply with the single word OK."}], label="probe")
            return f"{model:28s} ok   {time.time() - t:4.1f}s"
        except Exception as exc:  # noqa: BLE001
            return f"{model:28s} FAIL {str(exc)[:110]}"

    with cf.ThreadPoolExecutor(8) as ex:
        for line in ex.map(one, dict.fromkeys(CANDIDATES)):
            print(line)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument(
        "--models", default="", help="provider|model|KEY_ENV|rpm|threads, comma separated"
    )
    ap.add_argument("--minutes", type=float, default=0, help="wall-clock budget; 0 = no limit")
    ap.add_argument("--samples", action="store_true")
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    s = load_settings()
    if args.probe:
        probe(s)
        return 0

    specs = [WorkerSpec.parse(x) for x in args.models.split(",")]
    base = "sample_marketing_requests.csv" if args.samples else "marketing_requests.csv"
    requests = load_requests(Path(s.dataset_dir) / base)
    if args.limit:
        requests = requests[: args.limit]
    ckpt = args.checkpoint or f"checkpoints/{'samples' if args.samples else 'scored'}.jsonl"
    clients = {
        sp.name + sp.key_env: build_client(
            s.model_copy(
                update={
                    "llm_provider": sp.provider,
                    "llm_model": sp.model,
                    "llm_api_key_env": sp.key_env,
                    "llm_requests_per_minute": sp.rpm,
                }
            )
        )
        for sp in specs
    }
    store = CreativeStore("artifacts/creative")

    def build_worker(spec: WorkerSpec):
        repo = Repository(s.dataset_dir)
        return build_graph(clients[spec.name + spec.key_env], repo, store), repo

    done0 = len(load_checkpoint(ckpt))
    deadline = time.time() + args.minutes * 60 if args.minutes else None
    print(
        f"{len(requests)} cases, {done0} already done | workers: "
        + ", ".join(f"{x.name} {x.rpm}rpm x{x.threads}" for x in specs),
        flush=True,
    )
    t0 = time.time()
    summary = run_parallel(
        requests,
        specs,
        build_worker,
        ckpt,
        deadline=deadline,
        on_case=lambda r, rec: print(f"done {r.case_id} [{rec['meta'].get('model')}]", flush=True),
    )
    print(f"\n{summary.model_dump()} in {(time.time() - t0) / 60:.1f} min")
    print("usage:", summarize(UsageLog(s.usage_log_path).records())["total"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
