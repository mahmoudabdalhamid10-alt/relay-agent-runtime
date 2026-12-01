# Relay

Durable, replayable runs for AI agents.

Relay is a small agent runtime built around one idea: **the event log is the source of truth**.
Every model call, tool call, retry, escalation and human decision is appended to a log, and a run
can be resumed, replayed, audited or handed to a human from any checkpoint.

Most agent demos work once. Relay is about what happens the second time: when a tool times out,
the model returns junk, the budget runs out, or a run dies halfway with money already spent.

## What it does

- **Plans and executes** a goal as an ordered list of steps (tool call, model call, human question).
- **Checkpoints** after every step, so a run resumes exactly where it stopped.
- **Retries with backoff** on retryable failures, and stops retrying when the failure is permanent.
- **Circuit breaker** per tool, so a broken dependency fails fast instead of burning the budget.
- **Idempotency keys** for side-effecting tools: a resumed run does not write, send or charge twice.
- **Budget guards**: token spend and step caps are checked between steps.
- **Empty output is a failure**: a blank completion retries, then escalates. It is never recorded as success.
- **Escalation**: a failed step or a planned decision parks the run with one precise question.
- **Deterministic replay**: re-execute a finished run against recorded model and tool responses, with
  no external calls, and report any divergence between the original and the replay.

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env          # then fill RELAY_LLM_BASE / RELAY_LLM_KEY / RELAY_LLM_MODEL
python -m uvicorn app:app --port 8090
```

Open http://127.0.0.1:8090, type a goal, watch the timeline.

CLI:

```bash
python -m relay.cli "Fetch https://example.com and write a one sentence summary"
python -m relay.cli --run-id run_xxx --answer "skip the fetch, use what you know"
python -m relay.cli --run-id run_xxx --replay
python scripts/demo.py     # retry -> escalation -> resume -> replay, printed as a trace
```

## Architecture

```
goal ──> planner (JSON steps) ──> engine ──> step executor ──> event log (SQLite)
                                    │              │                 │
                                    │              ├─ tool registry (schema, retries, breaker, idempotency)
                                    │              └─ LLM client (backoff, JSON repair, empty-output guard)
                                    ├─ budget + step caps
                                    ├─ checkpoints
                                    └─ escalation ──> human answer ──> resume from checkpoint
                                                                  └─> replay (recorded responses only)
```

- `relay/store.py` append-only event log plus projections (`runs`, `steps`, `checkpoints`).
- `relay/engine.py` plan, drive, escalate, resume, replay.
- `relay/tools.py` tool registry and failure policy.
- `relay/llm.py` OpenAI-compatible client, JSON repair, replay client.
- `app.py` FastAPI app and the timeline UI in `static/index.html`.

The model is one component behind a narrow interface (`complete` / `json_complete`). Swapping
providers means changing a base URL.

## Event types

`run_created`, `run_started`, `llm_response`, `llm_error`, `llm_empty`, `plan_created`,
`step_started`, `tool_result`, `step_finished`, `escalated`, `human_decision`, `checkpoint`,
`budget_exceeded`, `replay_compared`, `run_finished`, `run_failed`, `engine_error`.

Every event carries `step_id`, `attempt` and a JSON payload, so the timeline is a complete
account of what the agent did and why.

## Tests

```bash
python -m pytest tests -q      # 10 tests, no network, deterministic
```

Covers retries, circuit breaker, idempotency, escalation and resume, empty-output handling,
deterministic replay and divergence reporting.

## Limits, honestly

- Single-process engine; runs are serialised per process. No distributed workers yet.
- SQLite storage. Fine for one box, not for a fleet.
- Replay is deterministic only for recorded model/tool responses. A tool with real-world side
  effects is not re-executed during replay, by design.
- The planner is a single model call with a fixed step grammar, not a free-form agent loop.

## Third-party code

- FastAPI, Uvicorn, httpx, Pydantic (BSD/MIT/Apache-2.0 respectively).
- SQLite via the Python standard library.
- The demo uses `https://example.com` (IANA reserved example domain).
