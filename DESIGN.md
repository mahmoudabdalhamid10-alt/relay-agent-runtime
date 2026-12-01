# Relay — durable, replayable agent runs

## Problem
Agent demos work once. In production they fail halfway: a tool times out, a model returns
bad JSON, a run dies with money already spent. You cannot tell what happened, and you cannot
safely re-run because side effects already fired.

## What Relay is
A small agent runtime built around an append-only event log. Every model call and tool call
is recorded. A run is a sequence of steps with checkpoints, so it can be resumed, replayed
deterministically, audited, and escalated to a human with a precise question.

## Architecture
- **Event log (SQLite, append-only)**: one row per event, ordered by (run_id, seq).
  Events are the source of truth; runs/steps tables are projections for querying.
- **Engine**: plans steps, executes them, records events, enforces guards.
- **LLM client**: OpenAI-compatible, JSON-schema structured output, repair loop on parse
  failure, retry with exponential backoff + jitter on 429/5xx.
- **Tool registry**: JSON-schema validated args, per-tool timeout, retry policy,
  idempotency keys for side-effecting tools, circuit breaker after repeated failure.
- **Guards**: max steps, token/cost budget, wall-clock cap, loop detection on repeated
  identical actions.
- **Escalation**: a step that exhausts retries, or the model asking for a decision, parks the
  run with a question. A human answer is an event; the run resumes from the checkpoint.
- **Replay**: re-executes a run against recorded model/tool responses (keyed by step+attempt),
  so no external calls fire. Divergence between recorded and replayed output is reported.

## Why it is not a wrapper
The interesting part is failure handling and inspectability: checkpoints, idempotency,
budgets, replay, escalation. The model is one component behind a narrow interface.

## Demo task
"Read this page and write a one-page brief" with an intentionally flaky tool and a budget cap,
showing: retry with backoff, escalation on exhausted retries, resume after human answer, and a
deterministic replay of the whole run.
