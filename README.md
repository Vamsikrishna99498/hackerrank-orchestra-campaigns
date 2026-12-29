# Are the Campaigns Working? An evidence-bound ad-budget agent

A LangGraph agent and evaluator built for the HackerRank Orchestrate challenge. For each of 500 marketing
requests (30 client campaigns) it recommends **which ads to fund, in which market, and how many dollars**,
leaves unsupported money unallocated, explains what would change the plan, and can propose a creative edit or
an A/B test. Output: `output.csv` (8-column schema from `problem_statement.md`).

## At a glance
| | |
|---|---|
| **Problem** | Allocate a budget across ads using only evidence available at each request's cutoff date, under spend limits and a protected secondary metric. |
| **Approach** | Hybrid: the LLM does judgment and writing; code does arithmetic, cutoff rules and hard constraints. |
| **Stack** | Python, LangGraph / LangChain, pydantic, SQLite + SQL views, OpenCV, pytest, ruff, uv. Models: Gemini 3.5 Flash-Lite, Groq `gpt-oss-120b`. |
| **Evaluator** | 13 checks per case across Evidence, Reasoning and Decision, re-derived from raw data; calibrated on 37 worked samples. |
| **Tests** | 102 unit tests (`uv run pytest`), including fake-LLM graph tests. |
| **Honest status** | 272 of 500 plans were written by the LLM agent; 228 come from the reference allocation rule (see Results). |

## Design decisions worth a look
- **The model never does the math.** Rates, costs, net value, caps and the unallocated amount are computed in
  code and checked by a verifier; the model chooses and explains. This keeps arithmetic
  errors out of the model's hands.
- **The evidence cutoff lives in SQL views, not in prompts.** Nothing published after `as_of` can reach the
  model, and a result counts as confirmed only once it has settled. Spend limits are versioned (in effect vs
  announced but not yet effective).
- **Deviations must be justified.** The planner starts from a reference allocation and may differ only by citing
  a rule stated in the request.
- **Fail closed.** If the verifier rejects a plan twice, a verified fallback is written instead of a guess.
- **Small bugs found by testing against samples:** shared per-scope caps (22/37 -> 37/37 sample allocations),
  float-style rounding to match published values, and a rule-versus-ask confusion in the interpret prompt.

## How it works
`LLM = judgment and writing; code = arithmetic, cutoff rules and hard constraints.`

```
request -> N0 guards -> N2 interpret (LLM) -> N4 judge evidence (LLM, only if needed)
        -> N7 plan (LLM) -> verifier (code) -> retry x2 -> reference-rule fallback -> output row
```
- **Data layer** (`src/orchestra/data`): the 8 SQLite files attached read-only; SQL views apply the
  evidence cutoff (`as_of`) everywhere, version the ad limits (in effect vs announced), and give per-delivery
  and pooled metrics. The agent never writes free SQL.
- **Metrics** (`metrics/`): exact-fraction cost per outcome, net value, rates, limit checks (a value exactly at
  the limit passes), tolerable counts, a reference allocator (reproduces all 37 worked sample allocations).
- **N2 interpret**: extracts asks and the rules a request states (minimum outcomes, shared caps, per-ad values,
  test prices...). Dated terms are resolved in code by `as_of`.
- **N4 judge**: only for deliveries whose target outcome has several snapshots or a measurement definition
  (about 24% of cases); pins the signed snapshot or marks a delivery unusable.
- **N7 plan**: starts from the reference allocation; any deviation must cite a rule in the request. Code owns the
  metrics table, unallocated amount, test cost / budget / deadline arithmetic and the core evidence refs.
- **Verifier**: budget, caps (ad, scope total, shared), eligibility, limits met, confirmed outcomes, citations
  visible at `as_of`, text hygiene. Violations go back to the model twice, then a verified fallback is used.
- **Creatives**: 60 images and 28 videos described once by a vision model (video frames chosen from the reported
  segment windows) and cached in `artifacts/creative/`; the planner reads them only when the request needs them.
- **Tools** (`tools/`): LangChain retrieval tools (brief, scopes, performance, reports, spend limits, A/B tests,
  creative inspection) and a bounded tool loop. The main run builds the same context in code; the tool loop is
  available for hard cases but was **not** used in the submitted run.
- **Parallel runner**: several models and keys at once, per-model pacing, shared resumable checkpoint, wall-clock
  deadline; cases not reached by a model get the reference-rule plan.

## Results of the submitted run
<!-- RESULTS:START -->
- **500 requests** in `output.csv`: **272 written by the LLM agent**, **228 filled with the reference-rule plan** (the LLM run was time-boxed).
  - Model-written plans by model: `google_genai/gemini-3.5-flash-lite` 257, `groq/openai/gpt-oss-120b` 15.
  - 2 model-run cases ended on the reference-rule fallback after the verifier rejected the model's text/plan.
  - Reference-rule rows follow the data rules (caps, eligibility, limits, budget) but do not apply rules that appear only in the question text and carry no creative or test narrative. They are marked `filled_without_model` in the checkpoint.
- **Evaluator verdicts (500 cases):** PASS 198, PASS* 302, FAIL 0. By dimension (PASS / PASS* / FAIL): evidence 272/228/0; reasoning 387/113/0; decision 499/1/0.
- **Final run usage:** 629 model calls, 990,092 input and 202,132 output tokens (see `evaluation/usage_report.md`).
- **Worked samples:** 36/37 allocations identical, 37/37 unallocated identical (run before the final run, same code).
<!-- RESULTS:END -->

## Evaluation (`evaluation/`)
`scripts/run_eval.py` checks every case on Evidence, Reasoning and Decision, re-deriving everything from the data
(see `evaluation/evaluation.md`), and calibrates against the worked samples. `evaluation/usage_report.md` has the
token and cost report. An optional LLM judge (`--llm-judge`) is advisory and was not used.

## Repo map
```
src/orchestra/  data/ metrics/ schemas/ guards/ llm/ creative/ graph/ tools/ run/ eval/   verify.py
scripts/        run_agent.py  run_parallel.py  finalize_output.py  run_eval.py  package_submission.py
tests/          102 tests         docs/  architecture + Mermaid diagrams         notebooks/  data exploration
evaluation/     evaluation.md (verdict per case) and usage_report.md              artifacts/creative/  88 cached descriptions
```
The challenge dataset is not in the repo; point `DATASET_DIR` at your copy.

## Run it
```
uv sync
cp .env.example .env          # add your key(s); never commit .env
uv run pytest
uv run python scripts/run_parallel.py --models "google_genai|gemini-3.5-flash-lite|GOOGLE_API_KEY|25|4" --minutes 20
uv run python scripts/finalize_output.py          # complete output.csv (reference-rule plan for unfinished cases)
uv run python scripts/run_eval.py --checkpoint checkpoints/scored_final.jsonl --usage-report
```

## Observe the agent in LangSmith Studio
```
uv sync --group dev
uv run langgraph dev           # opens Studio; run the graph with {"case_id": "case_17"}
```
`langgraph.json` points at `src/orchestra/studio.py`. Studio shows each node (guards, interpret, judge, plan,
write) with its inputs and outputs, and lets you re-run from any step. It needs a free LangSmith login in the
browser; put `LANGSMITH_API_KEY` in `.env` only if you want it. Keep `LANGSMITH_TRACING=false` (the default) to
send nothing to LangSmith's cloud; turning tracing on uploads prompts and request data. If your browser blocks
`localhost` (Safari, Brave), add `--tunnel`.

## Known limitations
- Models are free-tier and unequal (Gemini 3.5 Flash-Lite on two keys, Groq `gpt-oss-120b`); Mistral keys were
  not usable. Cases a model did not finish carry the reference-rule plan (valid, but no creative or test narrative).
- On the 37 worked samples, 36/37 allocations matched; the miss was a rule-versus-ask confusion in N2.
- Cost figures are list-price estimates (Gemini 3.5 Flash-Lite $0.30 / $2.50 per 1M tokens, from third-party
  pages); the runs themselves were free-tier.
- Audio cannot be heard: creatives are described from frames, so audio is known only where captioned.
