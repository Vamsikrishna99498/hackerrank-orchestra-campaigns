"""Write the final run numbers into README.md (between the RESULTS markers)."""

from __future__ import annotations

import collections
import re
from pathlib import Path

from orchestra.eval.usage_sections import build_sections
from orchestra.llm.usage import summarize
from orchestra.run.runner import load_checkpoint


def main() -> None:
    ck = load_checkpoint("checkpoints/scored_final.jsonl")
    model = [r for r in ck.values() if r["meta"].get("model")]
    free = [r for r in ck.values() if r["meta"].get("filled_without_model")]
    inner_fb = [r for r in model if r["meta"].get("fallback")]
    by_model = collections.Counter(r["meta"]["model"] for r in model)
    ev = Path("evaluation/evaluation.md").read_text(encoding="utf-8")
    verdicts = {
        v: int(m.group(1))
        for v in ("PASS", "PASS*", "FAIL")
        if (m := re.search(rf"\| {re.escape(v)} \| (\d+) \|", ev))
    }
    dim = re.findall(r"\| (evidence|reasoning|decision) \| (\d+) \| (\d+) \| (\d+) \|", ev)
    main = build_sections("outputs/usage.jsonl", 500)[0][1]
    tot = summarize(main)["total"]
    n_model = len(model)
    lines = [
        f"- **{len(ck)} requests** in `output.csv`: **{n_model} written by the LLM agent**"
        + (
            f", **{len(free)} filled with the reference-rule plan** (the LLM run did not reach them)."
            if free
            else ", none filled by rule (every row went through the LLM agent)."
        ),
        "  - Model-written plans by model: "
        + ", ".join(f"`{k}` {v}" for k, v in sorted(by_model.items()))
        + ".",
        f"  - {len(inner_fb)} model-run cases ended on the reference-rule fallback after the verifier rejected the model's text/plan.",
    ]
    if free:
        lines.append(
            "  - Reference-rule rows follow the data rules (caps, eligibility, limits, budget) but do not apply rules that appear only "
            "in the question text and carry no creative or test narrative. They are marked `filled_without_model` in the checkpoint."
        )
    lines += [
        "- **Evaluator verdicts (500 cases):** "
        + ", ".join(f"{k} {v}" for k, v in verdicts.items())
        + ". By dimension (PASS / PASS* / FAIL): "
        + "; ".join(f"{d} {a}/{b}/{c}" for d, a, b, c in dim)
        + ".",
        f"- **Final run usage:** {tot['calls']} model calls, {tot['input_tokens']:,} input and {tot['output_tokens']:,} output tokens "
        "(see `evaluation/usage_report.md`).",
        "- **Worked samples (37, `gemini-3.5-flash-lite`):** 37/37 allocations identical, 37/37 unallocated identical, "
        "270/270 decision-metric rows identical, 0 evaluator FAIL.",
    ]
    p = Path("README.md")
    t = p.read_text(encoding="utf-8")
    t = re.sub(
        r"<!-- RESULTS:START -->.*?<!-- RESULTS:END -->",
        "<!-- RESULTS:START -->\n" + "\n".join(lines) + "\n<!-- RESULTS:END -->",
        t,
        flags=re.S,
    )
    p.write_text(t, encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
