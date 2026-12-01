"""The run engine: plan, execute, checkpoint, escalate, resume, replay."""
from __future__ import annotations

import json
import re
import time
from typing import Any

from .llm import LLM, LLMError, ReplayLLM
from .store import Store
from .tools import Registry, ToolError

PLAN_SCHEMA = """{"steps": [{"id": "s1", "kind": "tool"|"llm"|"human",
  "title": "short human label",
  "tool": "<tool name, only for kind=tool>",
  "args": {"arg": "value or {goal} or {steps.s1}"},
  "instruction": "<what to produce, only for kind=llm>"}]}"""

PLANNER_PROMPT = """You are the planner inside Relay, a durable agent runtime.

Goal: {goal}

Available tools:
{tools}

Return JSON only, shape:
{schema}

Rules:
- 2 to 6 steps. Each step must be one of: a tool call, an llm step, or a human question.
- Use only the listed tools, with exactly their declared args.
- Reference earlier results with placeholders: {{goal}} and {{steps.<id>}}.
- Prefer a tool step for facts and an llm step to write prose.
- If the goal cannot be done without a decision only a human can make, add a human step last.
"""


class Engine:
    def __init__(self, store: Store, llm: LLM, registry: Registry, *, sleep=time.sleep):
        self.store = store
        self.llm = llm
        self.registry = registry
        self._sleep = sleep
        self._replay_llm: ReplayLLM | None = None

    # ------------------------------------------------------------------ plan
    def plan(self, run_id: str) -> list[dict]:
        run = self.store.get_run(run_id)
        if not run:
            raise ValueError(f"no such run: {run_id}")
        tools_txt = "\n".join(f"- {t['name']}({', '.join(t['args'])}) - {t['description']}"
                              for t in self.registry.describe())
        messages = [{"role": "user", "content": PLANNER_PROMPT.format(
            goal=run["goal"], tools=tools_txt, schema=PLAN_SCHEMA)}]
        started = time.time()
        data, res = self.llm.json_complete(messages, schema_hint=PLAN_SCHEMA)
        self._record_llm(run_id, "__plan__", 1, res, messages)
        self.store.add_spend(run_id, res.tokens)
        steps = self._normalise(data.get("steps") or [])
        if not steps:
            raise ValueError("planner returned no steps")
        for i, s in enumerate(steps):
            s["idx"] = i
            s["status"] = "pending"
            s["attempts"] = 0
            self.store.put_step(run_id, s)
        self.store.append(run_id, "plan_created", payload={
            "steps": [{k: s[k] for k in ("step_id", "kind", "title", "tool")} for s in steps],
            "latency_ms": int((time.time() - started) * 1000), "tokens": res.tokens})
        return steps

    def _normalise(self, raw: list[dict]) -> list[dict]:
        out = []
        for i, s in enumerate(raw[:8]):
            kind = s.get("kind") if s.get("kind") in ("tool", "llm", "human") else "llm"
            sid = str(s.get("id") or f"s{i + 1}")
            sid = re.sub(r"[^A-Za-z0-9_-]", "_", sid)[:24]
            if any(o["step_id"] == sid for o in out):
                sid = f"{sid}_{i}"
            tool = s.get("tool") if kind == "tool" else None
            if kind == "tool" and tool not in self.registry.names():
                kind, tool = "llm", None      # unknown tool: degrade to a model step, keep going
            out.append({"step_id": sid, "idx": i, "kind": kind,
                        "title": str(s.get("title") or sid)[:120], "tool": tool,
                        "spec": {"args": s.get("args") or {}, "instruction": s.get("instruction") or "",
                                 "question": s.get("question") or s.get("instruction") or ""}})
        return out

    # ------------------------------------------------------------------- run
    def run(self, run_id: str) -> dict:
        run = self.store.get_run(run_id)
        if not run:
            raise ValueError(f"no such run: {run_id}")
        if run["status"] in ("done", "failed", "awaiting_human"):
            return run
        self.store.set_run_status(run_id, "running")
        self.store.append(run_id, "run_started")
        steps = self.store.steps(run_id)
        if not steps:
            steps = self.plan(run_id)
        return self._drive(run_id, steps)

    def resume(self, run_id: str, answer: str) -> dict:
        run = self.store.get_run(run_id)
        if not run:
            raise ValueError(f"no such run: {run_id}")
        parked = [s for s in self.store.steps(run_id) if s["status"] == "awaiting_human"]
        if not parked:
            raise ValueError("run is not waiting on a human")
        step = parked[0]
        self.store.append(run_id, "human_decision", step_id=step["step_id"],
                          payload={"answer": answer})
        step["status"] = "done"
        step["output"] = {"answer": answer}
        step["ended_at"] = time.time()
        self.store.put_step(run_id, step)
        self.store.append(run_id, "step_finished", step_id=step["step_id"],
                          payload={"output": step["output"], "source": "human"})
        self.store.set_run_status(run_id, "running")
        self.store.checkpoint(run_id, step["step_id"], {"resumed_after": step["step_id"]})
        return self._drive(run_id, self.store.steps(run_id))

    def _drive(self, run_id: str, steps: list[dict]) -> dict:
        run = self.store.get_run(run_id)
        done_outputs: dict[str, Any] = {}
        for s in steps:
            if s["status"] == "done" and s.get("output") is not None:
                done_outputs[s["step_id"]] = s["output"]

        for step in steps:
            if step["status"] == "done":
                continue
            run = self.store.get_run(run_id)
            if run["spent_tokens"] > run["budget_tokens"]:
                self.store.append(run_id, "budget_exceeded",
                                  payload={"spent": run["spent_tokens"], "budget": run["budget_tokens"]})
                self.store.set_run_status(run_id, "awaiting_human",
                                          question="Token budget exhausted. Continue anyway?")
                return self.store.get_run(run_id) or run
            if step["idx"] >= run["max_steps"]:
                self.store.set_run_status(run_id, "failed", error="step cap reached")
                self.store.append(run_id, "run_failed", payload={"reason": "step cap reached"})
                return self.store.get_run(run_id) or run

            if self._replay_llm is not None:
                src = getattr(self, "_replay_source", None) or run_id
                hd = self.store.find_event(src, "human_decision", step_id=step["step_id"])
                if hd:
                    step["status"] = "done"
                    step["output"] = {"answer": hd["payload"].get("answer", "")}
                    step["ended_at"] = time.time()
                    self.store.put_step(run_id, step)
                    done_outputs[step["step_id"]] = step["output"]
                    self.store.append(run_id, "step_finished", step_id=step["step_id"],
                                      payload={"output": step["output"], "source": "recorded_human"})
                    self.store.checkpoint(run_id, step["step_id"], {"completed": list(done_outputs)})
                    continue

            step["status"] = "running"
            step["started_at"] = time.time()
            self.store.put_step(run_id, step)
            self.store.append(run_id, "step_started", step_id=step["step_id"],
                              payload={"kind": step["kind"], "title": step["title"],
                                       "tool": step["tool"]})

            if step["kind"] == "human":
                q = step["spec"].get("question") or "A human decision is needed."
                self.store.set_run_status(run_id, "awaiting_human", question=q)
                step["status"] = "awaiting_human"
                self.store.put_step(run_id, step)
                self.store.append(run_id, "escalated", step_id=step["step_id"],
                                  payload={"question": q, "reason": "planned_human_step"})
                self.store.checkpoint(run_id, step["step_id"], {"awaiting": step["step_id"]})
                return self.store.get_run(run_id) or run

            try:
                if step["kind"] == "tool":
                    output = self._run_tool(run_id, step, done_outputs)
                else:
                    output = self._run_llm(run_id, step, done_outputs)
            except _StepFailed as e:
                step["status"] = "awaiting_human"
                step["error"] = str(e)
                self.store.put_step(run_id, step)
                q = (f"Step '{step['title']}' failed after {step.get('attempts', 0)} attempt(s): {e}. "
                     f"How should Relay proceed?")
                self.store.set_run_status(run_id, "awaiting_human", question=q)
                self.store.append(run_id, "escalated", step_id=step["step_id"],
                                  payload={"question": q, "reason": "step_failed", "error": str(e)})
                self.store.checkpoint(run_id, step["step_id"], {"failed": step["step_id"]})
                return self.store.get_run(run_id) or run

            step["status"] = "done"
            step["output"] = output
            step["ended_at"] = time.time()
            self.store.put_step(run_id, step)
            done_outputs[step["step_id"]] = output
            self.store.append(run_id, "step_finished", step_id=step["step_id"], payload={"output": output})
            self.store.checkpoint(run_id, step["step_id"],
                                  {"completed": list(done_outputs), "step": step["step_id"]})

        self.store.append(run_id, "run_finished", payload={"status": "done"})
        self.store.set_run_status(run_id, "done")
        return self.store.get_run(run_id) or {}

    # -------------------------------------------------------------- executors
    def _resolve(self, value: Any, done_outputs: dict) -> Any:
        if isinstance(value, dict):
            return {k: self._resolve(v, done_outputs) for k, v in value.items()}
        if isinstance(value, list):
            return [self._resolve(v, done_outputs) for v in value]
        if not isinstance(value, str):
            return value

        def sub(m):
            token = m.group(1).strip()
            if token == "goal":
                return ""
            if token.startswith("steps."):
                sid = token[6:]
                out = done_outputs.get(sid)
                if out is None:
                    return ""
                if isinstance(out, dict):
                    return str(out.get("text") or out.get("value") or json.dumps(out)[:2000])
                return str(out)[:2000]
            return m.group(0)

        return re.sub(r"\{([^{}]+)\}", sub, value)

    def _run_tool(self, run_id: str, step: dict, done_outputs: dict) -> dict:
        args = self._resolve(step["spec"].get("args") or {}, done_outputs)
        idem = f"{run_id}:{step['step_id']}"
        if self._replay_llm is not None:  # replay: serve recorded result, never call out
            src = getattr(self, "_replay_source", None) or run_id
            rec = self.store.find_event(src, "tool_result", step_id=step["step_id"])
            if not rec:
                raise _StepFailed("replay divergence: no recorded tool result")
            if not rec["payload"].get("ok"):
                raise _StepFailed(rec["payload"].get("error") or "tool failed (replayed)")
            return rec["payload"].get("output") or {}
        result = self.registry.invoke(step["tool"], args, idempotency_key=idem, sleep=self._sleep)
        step["attempts"] = result.attempts
        self.store.append(run_id, "tool_result", step_id=step["step_id"], attempt=max(1, result.attempts),
                          payload={"tool": step["tool"], "args": args, "ok": result.ok,
                                   "attempts": result.attempts, "duration_ms": result.duration_ms,
                                   "deduplicated": result.deduplicated,
                                   "error": result.error,
                                   "output": result.value if result.ok else None})
        if not result.ok:
            raise _StepFailed(result.error or "tool failed")
        return result.value if isinstance(result.value, dict) else {"value": result.value}

    def _run_llm(self, run_id: str, step: dict, done_outputs: dict) -> dict:
        instruction = step["spec"].get("instruction") or step["title"]
        run = self.store.get_run(run_id) or {}
        context = "\n".join(f"- {sid}: {json.dumps(out)[:800]}" for sid, out in done_outputs.items())
        messages = [
            {"role": "system", "content": "You are a careful step inside Relay, an agent runtime. "
                                          "Answer only with the step output, no preamble."},
            {"role": "user", "content": f"Goal: {run.get('goal', '')}\n\nEarlier results:\n{context or '(none)'}"
                                        f"\n\nYour step: {instruction}"},
        ]
        attempt = 0
        if self._replay_llm is not None:
            self._replay_llm.current_step = step["step_id"]
            self._replay_llm.current_attempt = 1
            res = self._replay_llm.complete(messages)
        else:
            res = None
            for attempt in (1, 2):
                try:
                    res = self.llm.complete(messages)
                except LLMError as e:
                    self.store.append(run_id, "llm_error", step_id=step["step_id"], attempt=attempt,
                                      payload={"error": str(e), "retryable": e.retryable})
                    raise _StepFailed(str(e))
                self._record_llm(run_id, step["step_id"], attempt, res, messages)
                self.store.add_spend(run_id, res.tokens)
                if res.text.strip():
                    break
                self.store.append(run_id, "llm_empty", step_id=step["step_id"], attempt=attempt)
                messages = messages + [{"role": "user", "content": "Your previous reply was empty. "
                                                                  "Return the step output as plain text."}]
            if not res or not res.text.strip():
                raise _StepFailed("model returned empty output twice")
        return {"text": res.text.strip(), "tokens": res.tokens}

    def _record_llm(self, run_id: str, step_id: str, attempt: int, res, messages) -> None:
        self.store.append(run_id, "llm_response", step_id=step_id, attempt=attempt,
                          payload={"text": res.text, "tokens": res.tokens, "model": res.model,
                                   "latency_ms": res.latency_ms, "attempts": res.attempts,
                                   "prompt_chars": sum(len(m.get("content", "")) for m in messages)})

    # ---------------------------------------------------------------- replay
    def replay(self, run_id: str) -> dict:
        """Re-execute a finished run from recorded responses; report divergence."""
        original = self.store.get_run(run_id)
        if not original:
            raise ValueError(f"no such run: {run_id}")
        new_id = self.store.create_run(f"[replay] {original['goal']}",
                                       budget_tokens=original["budget_tokens"],
                                       max_steps=original["max_steps"],
                                       meta={"replay_of": run_id})

        def lookup(step_id: str, attempt: int):
            ev = self.store.find_event(run_id, "llm_response", step_id=step_id, attempt=attempt)
            return ev["payload"] if ev else None

        replay_llm = ReplayLLM(lookup)
        replay_llm.current_step = "__plan__"
        replay_llm.current_attempt = 1
        plan_ev = self.store.find_event(run_id, "plan_created")
        if not plan_ev:
            raise ValueError("original run has no plan to replay")
        steps = []
        for s in self.store.steps(run_id):
            copy = dict(s)
            copy["status"] = "pending"
            copy["attempts"] = 0
            copy["output"] = None
            copy["error"] = None
            self.store.put_step(new_id, copy)
            steps.append(copy)
        self.store.append(new_id, "plan_created", payload={"replayed_from": run_id})

        eng = Engine(self.store, self.llm, self.registry, sleep=self._sleep)
        eng._replay_llm = replay_llm
        eng._replay_source = run_id
        result = eng._drive(new_id, steps)

        diffs = []
        old = {s["step_id"]: s for s in self.store.steps(run_id)}
        for s in self.store.steps(new_id):
            o = old.get(s["step_id"])
            if o and json.dumps(o.get("output"), sort_keys=True) != json.dumps(s.get("output"), sort_keys=True):
                diffs.append({"step_id": s["step_id"], "original": o.get("output"), "replay": s.get("output")})
        self.store.append(new_id, "replay_compared", payload={"divergences": diffs,
                                                              "deterministic": not diffs})
        return {"run_id": new_id, "status": result.get("status"), "divergences": diffs,
                "deterministic": not diffs}


class _StepFailed(RuntimeError):
    pass
