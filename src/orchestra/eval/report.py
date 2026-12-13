"""Write evaluation/evaluation.md (one verdict per case) and evaluation/usage_report.md."""

from __future__ import annotations

from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

from orchestra.eval.checks import CaseEval
from orchestra.llm.usage import UsageRecord, summarize

DIMS = ("evidence", "reasoning", "decision")


def _cell(text: str, n: int = 110) -> str:
    return text.replace("|", "/").replace("\n", " ")[:n]


def write_evaluation_md(
    evals: list[CaseEval],
    path: str | Path,
    *,
    title: str,
    missing: list[str] | None = None,
    calibration: list[dict[str, Any]] | None = None,
    judge_used: bool = False,
) -> None:
    n = len(evals)
    verdicts = Counter(e.verdict for e in evals)
    fail_codes = Counter(c.id for e in evals for c in e.failed())
    warn_codes = Counter(c.id for e in evals for c in e.failed(severity="warning"))
    lines = [
        f"# {title}",
        "",
        f"Generated {date.today().isoformat()}. {n} case(s) evaluated"
        + (f"; {len(missing)} not run yet" if missing else "")
        + ". Verdicts: **PASS** (all checks pass), **PASS*** (passes; advisory warnings), "
        "**FAIL** (at least one error-level check failed).",
        "",
        "## How each case is judged",
        "",
        "- **Evidence**: the case id and the reports behind every funded slot are cited; every "
        "cited source exists, belongs to this case (or a peer of its campaign) and was visible at "
        "`as_of`; an interpretation trace shows the brief and scopes were read.",
        "- **Reasoning**: the metrics table is recomputed from the raw views and must match; "
        "completed comparisons use recorded arm IDs; proposed tests name arms, one change, what is "
        "held fixed and a decision rule, and their cost, budget-left and deadline fields are "
        "consistent; creative references (timestamp windows, copy lines) exist in the ad; the "
        "text is finished prose; pending or upcoming items are mentioned.",
        "- **Decision**: allocations plus unallocated equal the budget; scope and ad caps, shared "
        "caps and eligibility hold; every funded slot has a confirmed outcome and meets the secondary "
        "limit; the funded set follows the client's objective (reference rule plus the request's "
        "stated rules).",
        "- Checks are deterministic and re-derive everything from the dataset."
        + (" An LLM judge added advisory claim-support checks." if judge_used else ""),
        "",
        "## Summary",
        "",
        "| Verdict | Cases | Share |",
        "|---|---|---|",
    ]
    for v in ("PASS", "PASS*", "FAIL"):
        lines.append(
            f"| {v} | {verdicts[v]} | {100 * verdicts[v] / n:.1f}% |" if n else f"| {v} | 0 | 0% |"
        )
    lines += ["", "| Dimension | PASS | PASS* | FAIL |", "|---|---|---|---|"]
    for d in DIMS:
        c = Counter(e.dimension_verdict(d) for e in evals)  # type: ignore[arg-type]
        lines.append(f"| {d} | {c['PASS']} | {c['PASS*']} | {c['FAIL']} |")
    if fail_codes:
        lines += [
            "",
            "Most common failures: "
            + ", ".join(f"`{k}` ×{v}" for k, v in fail_codes.most_common(8)),
        ]
    if warn_codes:
        lines += [
            "",
            "Most common warnings: "
            + ", ".join(f"`{k}` ×{v}" for k, v in warn_codes.most_common(8)),
        ]
    if calibration:
        k = len(calibration)
        pct = lambda key: f"{sum(bool(c[key]) for c in calibration)}/{k}"  # noqa: E731
        rows = sum(c["metrics_rows_equal"] for c in calibration)
        total = sum(c["metrics_rows_total"] for c in calibration)
        recall = sum(c["evidence_recall"] for c in calibration) / k
        lines += [
            "",
            f"## Calibration against the {k} worked sample plans",
            "",
            "| Measure | Result |",
            "|---|---|",
            f"| Allocations identical | {pct('alloc_exact')} |",
            f"| Same funded slots | {pct('alloc_same_slots')} |",
            f"| Unallocated amount identical | {pct('unallocated_equal')} |",
            f"| Decision-metric rows identical | {rows}/{total} |",
            f"| Evidence refs recall (sample refs also cited) | {100 * recall:.0f}% |",
            f"| Comparison kinds (analyzed/proposed) identical | {pct('comparison_kinds_equal')} |",
            f"| Creative recommendation presence identical | {pct('creative_rec_presence_equal')} |",
        ]
    lines += [
        "",
        "## Verdict per case",
        "",
        "| case_id | Verdict | Evidence | Reasoning | Decision | Notes |",
        "|---|---|---|---|---|---|",
    ]
    for e in sorted(evals, key=lambda x: x.case_id):
        notes = "; ".join(f"{c.id}: {c.detail}" for c in e.failed()) or "; ".join(
            f"{c.id}: {c.detail}" for c in e.failed(severity="warning")
        )
        lines.append(
            f"| {e.case_id} | {e.verdict} | {e.dimension_verdict('evidence')} | "
            f"{e.dimension_verdict('reasoning')} | {e.dimension_verdict('decision')} | {_cell(notes)} |"  # type: ignore[arg-type]
        )
    if missing:
        lines += [
            "",
            "Not yet run: " + ", ".join(missing[:40]) + (" ..." if len(missing) > 40 else ""),
        ]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _usage_table(
    records: list[UsageRecord],
    n_requests: int,
    prices: dict[str, tuple[float, float]] | None,
) -> tuple[list[str], float | None]:
    s = summarize(records)
    lines = [
        "| Provider | Model | Calls | Cached replays | Input tokens | Output tokens | Total tokens | Est. cost (USD) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    total_cost: float | None = 0.0
    for model, m in sorted(s["per_model"].items()):
        cost = None
        if prices and model in prices:
            cost = (
                m["input_tokens"] * prices[model][0] + m["output_tokens"] * prices[model][1]
            ) / 1e6
        total_cost = None if (cost is None or total_cost is None) else total_cost + cost
        lines.append(
            f"| {model.split('/')[0] if '/' in model else 'google_genai'} | "
            f"{model.split('/', 1)[-1]} | {m['calls']} | {m['cached_calls']} | {m['input_tokens']:,} | "
            f"{m['output_tokens']:,} | {m['input_tokens'] + m['output_tokens']:,} | "
            f"{'n/a' if cost is None else f'{cost:.4f}'} |"
        )
    tt = s["total"]
    lines.append(
        f"| **Total** | | {tt['calls']} | {tt['cached_calls']} | {tt['input_tokens']:,} | "
        f"{tt['output_tokens']:,} | {tt['total_tokens']:,} | "
        f"{'n/a' if total_cost is None else f'{total_cost:.4f}'} |"
    )
    lines += [
        "",
        "| Per request | Value |",
        "|---|---|",
        f"| Requests | {n_requests} |",
        f"| Average model calls | {tt['calls'] / n_requests:.2f} |",
        f"| Average tokens | {tt['total_tokens'] / n_requests:,.0f} |",
        f"| Estimated cost per request (USD) | {'n/a' if total_cost is None else f'{total_cost / n_requests:.5f}'} |",
    ]
    return lines, total_cost


def write_usage_report(
    sections: list[tuple[str, list[UsageRecord], int]],
    path: str | Path,
    *,
    prices: dict[str, tuple[float, float]] | None = None,
    note: str = "",
) -> None:
    """sections: (title, records, number of requests for the per-request averages).
    prices: model -> (USD per million input tokens, USD per million output tokens)."""
    lines = [
        "# Token usage and cost",
        "",
        note
        or "Usage logged by the LLM client for every model call. Cached replays are listed with the "
        "tokens of the original call, so totals reflect the full run.",
        "",
    ]
    grand: list[UsageRecord] = []
    for title, records, n in sections:
        table, _ = _usage_table(records, n, prices)
        lines += [f"## {title}", ""] + table + [""]
        grand += records
    if len(sections) > 1:
        table, _ = _usage_table(grand, sections[0][2], prices)
        lines += (
            ["## Overall (all sections; per-request averages use the main run's request count)", ""]
            + table
            + [""]
        )
    lines += [
        "Billing: the runs used free-tier keys, so nothing was charged. Estimated cost applies the "
        "per-million-token list price given for a model; n/a means no price was applied.",
    ]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
