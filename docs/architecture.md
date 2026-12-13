# Architecture and design (final)

Legend: ✅ built and tested · ⬜ planned. "LLM" = judgment or writing. "Code" = deterministic math and rule enforcement.

## 1. System overview

```mermaid
flowchart LR
    subgraph IN[Inputs]
        REQ[marketing_requests.csv<br/>500 cases]
        BR[campaign_briefs/*.md]
        DB[(8 SQLite files)]
        MEDIA[media/ jpg + mp4]
    end

    subgraph DATA[Data layer ✅]
        REPO[Repository<br/>ATTACH read-only + ctx as_of]
        VIEWS[[SQL views<br/>slots · delivery_metrics · pooled_metrics<br/>outcome/secondary snapshots · ab_arms<br/>video_segments · peers]]
    end

    subgraph CRE[Creative layer ⬜]
        PRE[Preprocess once<br/>images + ffmpeg keyframes]
        VLM[VLM descriptions<br/>on-screen text, timestamps]
        CCACHE[(creative cache JSON)]
    end

    subgraph LLMKIT[LLM kit ✅ written]
        FAC[factory<br/>LLM_PROVIDER / LLM_MODEL / key env name]
        CACHE[(response cache)]
        RATE[rate limiter + retry]
        USAGE[usage logger<br/>tokens per call]
    end

    subgraph AGENT[Agent graph ⬜ LangGraph]
        G[Bounded stages N1–N9<br/>+ tool loop for hard cases]
    end

    subgraph METRICS[Metrics ✅]
        CALC[calculators<br/>exact fractions]
        DEC[build_decision_metrics]
    end

    subgraph OUT[Outputs]
        CSV[output.csv]
        CKPT[(checkpoints JSONL<br/>resume after limits)]
        EVALMD[evaluation/evaluation.md]
        USE[evaluation/usage_report.md]
    end

    REQ --> REPO
    BR --> REPO
    DB --> REPO --> VIEWS
    MEDIA --> PRE --> VLM --> CCACHE
    VIEWS --> G
    CCACHE --> G
    CALC --> DEC --> G
    FAC --> G
    CACHE --- FAC
    RATE --- FAC
    USAGE --- FAC
    G --> CKPT --> CSV
    CSV --> EVAL[Evaluator ⬜]
    VIEWS --> EVAL
    EVAL --> EVALMD
    USAGE --> USE
```

## 2. The agent graph (one case)

```mermaid
flowchart TD
    N0["N0 input guards — code ✅<br/>check_request (errors stop the case, warnings logged)<br/>injection tripwire = log only"]
    N1["N1 load_case — code ✅<br/>set ctx(as_of, event, metric)<br/>brief · scopes · slots"]
    N2["N2 interpret_case — LLM ⬜<br/>CaseCard: asks[], per-ad values from text,<br/>test prices/deadline, special rules"]
    N3["N3 build_evidence — code ✅<br/>delivery + pooled rows, caps,<br/>pending / upcoming limits, deadline timing"]
    FLAG{"hard case?<br/>snapshot conflict · odd definition ·<br/>missing data · peer use"}
    LOOP["Tool loop — LLM + tools ⬜<br/>get_brief · query_performance · get_reports<br/>inspect_creative · get_ab_test"]
    N4["N4 judge_evidence — LLM ⬜<br/>which reports count (measurement_definition)<br/>pool or not · peer comparable?"]
    N5["N5 compute_metrics — code ✅<br/>cost/outcome · net value · rates ·<br/>meets_limit · tolerable count · projections"]
    N6["N6 creative_probe — VLM ⬜<br/>only if a creative detail matters:<br/>cached description + segment timestamps"]
    N7["N7 plan — LLM ⬜<br/>allocations · creative recs · A/B designs<br/>answers each ask · rationale"]
    N8{"N8 verify — code ⬜<br/>budget sum · caps · eligibility<br/>limit pass · IDs real and visible at as_of"}
    N9["N9 write_row — code ⬜<br/>8 columns → checkpoint → output.csv"]

    N0 --> N1 --> N2 --> N3 --> FLAG
    FLAG -- yes --> LOOP --> N4
    FLAG -- no --> N4
    N4 --> N5 --> N6 --> N7 --> N8
    N8 -- "violations (max 2 retries)" --> N7
    N8 -- ok --> N9
```

## 3. Who decides what

| Decision | Who | Why |
|---|---|---|
| Request sanity, injection tripwire, fencing untrusted text in prompts | Code (N0) | Dataset is clean today; cheap insurance. Tripwire logs, never blocks |
| Which reports are visible at the cutoff, status, pending vs confirmed | Code (views) | Pure rule; must never be skipped |
| Does a `measurement_definition` disqualify a number (placeholder, dashboard, open review)? | LLM (N4) | Needs reading; 2 scored cases show the latest snapshot can be the wrong one |
| Cost per outcome, net value, rates, limit pass/fail, tolerable count, projections | Code | Exact math, tested on 270 sample rows |
| Per-ad value in the question text, test prices, deadlines, special rules | LLM (N2) | Free text |
| Pool deliveries or keep separate; peer ad comparable or not | LLM (N4) | Judgment on audience, goal, window |
| Which ads to fund and how much | LLM (N7) | Judgment under the client objective |
| Budget sum, caps, eligibility, no funding on failed/unknown limit | Code (N8) | Hard constraints; LLM cannot override |
| Creative claims, timestamps, A/B designs, new-creative briefs | LLM/VLM (N6, N7) | Needs seeing and writing |

## 4. Evidence cutoff (as_of) inside the data layer

```mermaid
flowchart LR
    R[Report row] --> V{"reported_on <= as_of?"}
    V -- no --> X[ignored]
    V -- yes --> S{"value present and<br/>settles_on <= as_of?"}
    S -- no --> P["pending / unavailable<br/>meets_limit = null"]
    S -- yes --> C["confirmed snapshot"]
    C --> K{"several snapshots?"}
    K -- "yes, definitions differ" --> J["flag → N4 judges<br/>(signed review vs dashboard export)"]
    K -- no --> U[use it]
    L["Ad limits are versioned"] --> L1["binding = latest effective_on <= as_of"]
    L --> L2["upcoming = announced, not yet effective<br/>→ 'what would change the plan'"]
```

## 5. Evaluator

```mermaid
flowchart TD
    ROW[output.csv row + case request] --> E["Evidence ⬜<br/>brief + scope retrieved · cited IDs exist<br/>visible at as_of · right success_event rows"]
    ROW --> R["Reasoning ⬜<br/>recompute metrics from views ·<br/>LLM judge: creative citations,<br/>A/B arms/varied/fixed/decision rule,<br/>cost + timing when given"]
    ROW --> D["Decision ⬜<br/>alloc + unallocated = budget · caps ·<br/>eligibility · no funding on failed/unknown limit ·<br/>objective followed"]
    SAMPLE[37 sample plans] -. calibrate .-> R
    SAMPLE -. calibrate .-> D
    E --> V[verdict per case_id]
    R --> V
    D --> V
    V --> MD[evaluation/evaluation.md]
    LOG[usage log] --> UR[evaluation/usage_report.md]
```

## 6. Repository layout

```
src/orchestra/
  guards/    input.py: check_request · scan_untrusted_text · wrap_untrusted ✅
  schemas/   request ✅  output (metric rows ✅; allocations, comparisons, evidence ⬜)
  data/      views.sql ✅  repository.py ✅
  metrics/   calculators ✅  decision ✅
  config.py  Settings (env only; key variable name, never the key) ✅
  llm/       types · cache · usage · client · fake · factory   ✅ written (Step 3)
  creative/  keyframes · VLM description cache                  ⬜ (Step 4)
  tools/     LangChain tools over data + creative cache          ⬜ (Step 5)
  graph/     state · nodes N1–N9 · build                        ⬜ (Step 5)
  eval/      checks · judge · sample scoring · reports          ⬜ (Step 6)
scripts/     preprocess_media · run_agent · run_eval            ⬜
tests/       repository ✅ metrics ✅ guards · llm (written)
evaluation/  evaluation.md · usage_report.md                    ⬜ (final run)
```
