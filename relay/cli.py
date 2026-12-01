"""Tiny CLI: run a goal, answer an escalation, or replay a run."""
from __future__ import annotations

import argparse
import json
import sys

from .engine import Engine
from .env import load_env
from .llm import LLM
from .store import Store
from .tools import default_registry


def build(db: str = "relay.db"):
    load_env()
    store = Store(db)
    return store, Engine(store, LLM(), default_registry("data/out"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="relay")
    ap.add_argument("goal", nargs="?", default="")
    ap.add_argument("--db", default="relay.db")
    ap.add_argument("--answer", default="", help="answer a parked run and resume it")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    store, engine = build(a.db)
    if a.answer:
        run = engine.resume(a.run_id, a.answer)
    elif a.replay:
        print(json.dumps(engine.replay(a.run_id), indent=2, default=str))
        return 0
    elif a.goal:
        run_id = store.create_run(a.goal, budget_tokens=40000, max_steps=8)
        run = engine.run(run_id)
    else:
        print("usage: python -m relay.cli \"goal\" | --answer ... --run-id ... | --replay --run-id ...")
        return 2

    out = {"run": run, "steps": store.steps(run["id"]),
           "events": [{"seq": e["seq"], "type": e["type"], "step_id": e["step_id"]}
                      for e in store.events(run["id"])]}
    print(json.dumps(out, indent=2, default=str) if a.json else
          f"run {run['id']} status={run['status']}\n" +
          "\n".join(f"  [{s['idx']}] {s['step_id']:<6} {s['kind']:<5} {s['status']:<14} {s['title']}"
                    for s in out["steps"]) +
          (f"\nquestion: {run['question']}" if run.get("question") else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
