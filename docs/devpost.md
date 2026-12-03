# Relay: durable, replayable runs for AI agents

## Tagline
An agent runtime where the event log is the source of truth, so every run can be resumed, audited and replayed.

## Inspiration
Most agent demos work once. The second time is where they break: a tool times out, the model returns an empty answer, the budget runs out, or a run dies halfway with money already spent. We wanted a small runtime that treats those failures as the normal case.

## What it does
You give Relay a goal. It plans ordered steps (tool call, model call, or a question for a human), runs them, and writes every model call, tool call, retry, escalation and human decision to an append-only log.
- Checkpoints after every step: a run resumes exactly where it stopped.
- Retries with backoff on retryable failures, and a stop on permanent ones. A circuit breaker per tool fails fast when a dependency is down.
- Idempotency keys for side-effecting tools, so a resumed run does not write or send twice.
- Token and step budgets checked between steps.
- An empty model output counts as a failure: it retries, then escalates. It is never recorded as success.
- Escalation parks the run with one precise question; a human answer resumes it from the checkpoint.
- Deterministic replay re-executes a finished run against recorded model and tool responses, makes no external calls, and reports any divergence from the original.

## How we built it
Python, FastAPI and SQLite. `relay/store.py` is the event log plus projections. `relay/engine.py` plans, drives, escalates, resumes and replays. `relay/tools.py` holds the tool registry and failure policy. `relay/llm.py` is an OpenAI-compatible client with backoff, JSON repair and a replay client. The UI is one static page that shows the timeline, a step inspector and the escalation box. The model sits behind a narrow interface, so changing provider means changing a base URL. 10 pytest tests run with no network.

## Challenges
Making replay honest: the log has to hold enough to rerun a step with no network, and the replay has to say so when it does not match. Deciding that an empty completion is a failure, not a success, changed several code paths.

## What we learned
Put the log first and most reliability features become small projections of it. Resume, audit and replay all read the same events.

## What's next
Multi-agent runs that share one log, pluggable stores beyond SQLite, and a diff view between a run and its replay.

## Built with
Python, FastAPI, SQLite, Uvicorn, Pydantic, pytest, Docker, Render. LLM calls go to an OpenAI-compatible API (model glm-5.3-flash through Adaption Labs).

## AI disclosure and credits
The contest rules ask for disclosure of AI assistance and open-source use, so: the code was written with help from an AI coding assistant, working under the entrant's direction, and the video narration is AI-generated speech. All core code was written during the contest period (Dec 1 to Dec 7, 2026). Open-source libraries used: FastAPI, Uvicorn, Pydantic, pytest, and the Python standard library, each under its own license. The repository is MIT licensed.

## Links
- Live demo: https://relay-agent-runtime.onrender.com/ (free instance: the first load can take about a minute to wake)
- Code: https://github.com/mahmoudabdalhamid10-alt/relay-agent-runtime
