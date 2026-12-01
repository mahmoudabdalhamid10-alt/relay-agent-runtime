"""Fast, deterministic tests. No network: a scripted fake model stands in for the LLM."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from relay.engine import Engine          # noqa: E402
from relay.llm import LLMResult          # noqa: E402
from relay.store import Store            # noqa: E402
from relay.tools import (ToolError, ToolSpec, default_registry)  # noqa: E402


class FakeLLM:
    """Returns queued JSON for the planner and queued text for llm steps."""

    def __init__(self, plan: dict, texts: list[str] | None = None):
        self.plan = plan
        self.texts = list(texts or [])
        self.calls = 0

    def json_complete(self, messages, *, schema_hint, temperature=0.2, max_tokens=1200):
        return self.plan, LLMResult(text=json.dumps(self.plan), tokens=10, model="fake")

    def complete(self, messages, *, json_mode=False, temperature=0.2, max_tokens=1200):
        self.calls += 1
        text = self.texts.pop(0) if self.texts else "fake output"
        return LLMResult(text=text, tokens=12, model="fake")


@pytest.fixture()
def store(tmp_path):
    s = Store(tmp_path / "t.db")
    yield s
    s.close()


def make_engine(store, plan, texts=None, out_dir=None):
    reg = default_registry(out_dir or (Path(store.path).parent / "out"))
    return Engine(store, FakeLLM(plan, texts), reg, sleep=lambda _s: None)


def plan(*steps):
    return {"steps": list(steps)}


def test_store_sequence_and_checkpoint(store):
    rid = store.create_run("goal")
    a = store.append(rid, "one")
    b = store.append(rid, "two")
    assert (a, b) == (1, 2) or b == a + 1
    seq = store.checkpoint(rid, "s1", {"done": ["s1"]})
    cp = store.latest_checkpoint(rid)
    assert cp["seq"] == seq and cp["state"]["done"] == ["s1"]


def test_tool_validation_rejects_bad_args(store):
    reg = default_registry(Path(store.path).parent / "out")
    r = reg.invoke("calculator", {"expression": "1+1", "bogus": 1})
    assert not r.ok and "unexpected args" in r.error
    r2 = reg.invoke("calculator", {"expression": "__import__('os')"})
    assert not r2.ok and "may only contain" in r2.error


def test_tool_retries_then_succeeds(store):
    reg = default_registry(Path(store.path).parent / "out")
    calls = {"n": 0}

    def flaky(x: str):
        calls["n"] += 1
        if calls["n"] < 3:
            raise ToolError("boom", retryable=True)
        return {"x": x}

    reg.register(ToolSpec("f", "test", {"x": "string"}, ["x"], flaky, max_attempts=3))
    r = reg.invoke("f", {"x": "a"}, sleep=lambda _s: None)
    assert r.ok and r.attempts == 3


def test_circuit_breaker_opens(store):
    reg = default_registry(Path(store.path).parent / "out")

    def always(x: str):
        raise ToolError("nope", retryable=True)

    reg.register(ToolSpec("bad", "test", {"x": "string"}, ["x"], always, max_attempts=1))
    for _ in range(3):
        reg.invoke("bad", {"x": "a"}, sleep=lambda _s: None)
    r = reg.invoke("bad", {"x": "a"}, sleep=lambda _s: None)
    assert not r.ok and "circuit open" in r.error


def test_idempotent_side_effect_runs_once(store):
    reg = default_registry(Path(store.path).parent / "out")
    r1 = reg.invoke("write_file", {"path": "a.txt", "content": "hi"}, idempotency_key="k1")
    r2 = reg.invoke("write_file", {"path": "a.txt", "content": "hi"}, idempotency_key="k1")
    assert r1.ok and r2.ok and r2.deduplicated


def test_plan_and_run_happy_path(store):
    eng = make_engine(store, plan(
        {"id": "s1", "kind": "tool", "title": "calc", "tool": "calculator",
         "args": {"expression": "2*21"}},
        {"id": "s2", "kind": "llm", "title": "say it", "instruction": "state the number"},
    ), texts=["The answer is 42."])
    rid = store.create_run("compute 2*21 then say it")
    run = eng.run(rid)
    assert run["status"] == "done"
    steps = store.steps(rid)
    assert steps[0]["output"]["value"] == 42
    assert steps[1]["output"]["text"] == "The answer is 42."


def test_failure_escalates_and_resumes(store):
    eng = make_engine(store, plan(
        {"id": "s1", "kind": "tool", "title": "flaky", "tool": "flaky_fetch",
         "args": {"url": "https://example.com", "fail_times": 9}},
        {"id": "s2", "kind": "llm", "title": "write", "instruction": "write a line"},
    ), texts=["A line."])
    rid = store.create_run("fetch then write")
    run = eng.run(rid)
    assert run["status"] == "awaiting_human"
    assert "failed after 3 attempt" in run["question"]
    run = eng.resume(rid, "skip the fetch and write anyway")
    assert run["status"] == "done"
    assert store.steps(rid)[0]["output"] == {"answer": "skip the fetch and write anyway"}


def test_empty_model_output_is_a_failure(store):
    eng = make_engine(store, plan(
        {"id": "s1", "kind": "llm", "title": "write", "instruction": "write something"},
    ), texts=["", "   "])
    rid = store.create_run("write something")
    run = eng.run(rid)
    assert run["status"] == "awaiting_human"
    assert "empty output" in run["question"]


def test_replay_is_deterministic(store):
    eng = make_engine(store, plan(
        {"id": "s1", "kind": "tool", "title": "calc", "tool": "calculator",
         "args": {"expression": "6*7"}},
        {"id": "s2", "kind": "llm", "title": "say", "instruction": "say the number"},
    ), texts=["42."])
    rid = store.create_run("compute and say")
    eng.run(rid)
    out = eng.replay(rid)
    assert out["deterministic"] is True and out["divergences"] == []
    assert store.get_run(out["run_id"])["status"] == "done"


def test_replay_reports_divergence_when_recording_missing(store):
    eng = make_engine(store, plan(
        {"id": "s1", "kind": "tool", "title": "calc", "tool": "calculator",
         "args": {"expression": "6*7"}},
    ))
    rid = store.create_run("compute")
    eng.run(rid)
    # corrupt the recording the replay depends on
    with store._lock:
        store._conn.execute("DELETE FROM events WHERE run_id=? AND type='tool_result'", (rid,))
        store._conn.commit()
    out = eng.replay(rid)
    assert out["deterministic"] is False or store.get_run(out["run_id"])["status"] != "done"
