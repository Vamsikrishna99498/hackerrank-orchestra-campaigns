# skills.md — Reusable Playbooks

## Skill 1: Context Intake & Architecture Design
- **Trigger:** Pasting project context, requesting clarifying questions, or asking for architecture/design research.
- **Steps:**
  1. Summarize understood goals, inputs, constraints, and unknowns.
  2. Ask focused questions on data, model/agent behavior, evaluation metrics, and scope.
  3. Present full synthesized understanding, proposed tech stack (`uv`-managed), folder structure, components, and a diagram.
  4. Hold off on implementation until design sign-off.

## Skill 2: Modular Code & Check-In Loop
- **Trigger:** Building Python modules, `pydantic` schemas, `LangChain`/`LangGraph` nodes, or ML/DL pipelines.
- **Steps:**
  1. List planned modules and responsibilities before creating files.
  2. Write a small code chunk with `pydantic` validation and `ruff`-compliant formatting (`uv run ruff check`).
  3. Summarize the chunk, ask a verification question about edge cases/state/shapes, and ask whether to continue.

## Skill 3: Gated Train / Validate / Test Run
- **Trigger:** Preparing model training, validation, graph execution benchmarks, or test suites.
- **Steps:**
  1. Announce the exact `uv run` command, dataset/split or test scope, and compute/API/tracing (`LangSmith`) impact.
  2. Wait for approval before running tests or training.
  3. Run `uv run ruff check` and requested tests/runs, then report concise results (or full details if requested).

## Skill 4: Atomic Git Commit
- **Trigger:** Completing a discrete, verified unit of work.
- **Steps:**
  1. Stage only files belonging to that coherent change (include `pyproject.toml` and `uv.lock` when dependencies changed; exclude `.env*`, `.venv/`, data dumps, and build artifacts).
  2. Commit atomically with a clear `type(scope): summary` message.