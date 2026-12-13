# CLAUDE.md — ML, DL, GenAI & Agentic AI Workspace

## Scope & Sandbox Rules
- Operate strictly inside the current project directory (`./`). Do not read, reference, or modify parent directories, sibling folders, home directories, or `.env*` files.
- Never inspect, print, or use API keys, tokens, credentials, or secrets. Rely on environment variable names or `pydantic` config schemas rather than raw secret values.
- Use `uv` for all Python environment management, dependency installation (`uv add` / `uv sync`), and script/tool execution (`uv run`). Never use raw `pip`, `poetry`, or global Python commands.
- Use `ruff` (`uv run ruff check` / `uv run ruff format`) for linting/formatting and `pydantic` (`BaseModel`) for structured inputs, outputs, graph states, and configs.

## Core Stack
- Package & Env Manager: `uv`
- Language & Data/ML: Python, `pandas`, `numpy`, `matplotlib`, `scikit-learn`, `PyTorch` or `TensorFlow`, `pydantic`, `ruff`
- GenAI & Agents: `LangChain`, `LangGraph`, `LangSmith`
- Confirm the exact stack and proposed folder layout with me before writing application code.

## Context, Questions & Architecture Phase
1. **Understand First:** When I paste context, summarize what you understand before taking action.
2. **Clarifying Questions:** When I ask for questions, ask concise, high-impact questions to clarify requirements, data, and constraints, then restate your full understanding once answered.
3. **Architecture & Design Gate:** When I say we need architecture/design research instead of starting the project, do not build yet. Ask design questions, propose components and a text/Mermaid architecture diagram, iterate with me, and wait until we finalize the design before coding.

## Modularity, Small Edits & Code Check-Ins
- Design modular code (e.g., `src/data/`, `src/features/`, `src/models/`, `src/graphs/`, `src/schemas/`, `src/eval/`).
- Before creating new modules, tell me which modules you plan to create and why.
- Write code in small, focused pieces; after each piece, tell me what you wrote, ask whether to continue, and ask 1–2 targeted check questions so I verify the logic.

## Training, Validation & Testing Gate
- Before starting any training, validation, or evaluation/testing run (`uv run ...`), state what will run, on what data/split, and expected cost/time, and wait for my go-ahead before running tests/training.

## Git Discipline
- Initialize and maintain a clean Git repository for the project with atomic commits per logical change and clear commit messages, without requiring me to micromanage every git command. Keep `pyproject.toml` and `uv.lock` committed cleanly when dependencies change.

## Explanations & Auto Mode
- After completing a task, give a short summary by default; give a full, detailed explanation only when I ask.
- When operating in auto mode, take small atomic actions and pause to ask what to do next at key milestones.

## Subagents / Multiple Agents
- Never launch multiple agents or subagents without first explaining each agent's role, what each one will do on the task, and getting my explicit permission.