"""End-to-end demo: retry, escalate, resume, replay. Prints a compact trace."""
from __future__ import annotations

import sys

sys.path.insert(0, ".")
from relay.engine import Engine            # noqa: E402
from relay.env import load_env             # noqa: E402
from relay.llm import LLM                  # noqa: E402
from relay.store import Store              # noqa: E402
from relay.tools import default_registry   # noqa: E402


def trace(store, run_id, title):
    print(f"\n=== {title} ({run_id}) ===")
    for e in store.events(run_id):
        p = e["payload"]
        extra = ""
        if e["type"] == "tool_result":
            extra = f" ok={p['ok']} attempts={p['attempts']} err={p.get('error')}"
        elif e["type"] == "step_finished":
            out = p.get("output") or {}
            extra = f" -> {str(out.get('text') or out)[:110]}"
        elif e["type"] == "escalated":
            extra = f" ? {p['question'][:120]}"
        elif e["type"] == "human_decision":
            extra = f" : {p['answer'][:80]}"
        print(f"  {e['seq']:>3} {e['type']:<16} {(e['step_id'] or ''):<6}{extra}")


def main():
    load_env()
    store = Store("relay.db")
    reg = default_registry("data/out")
    eng = Engine(store, LLM(), reg)

    run_id = store.create_run(
        "Fetch https://example.com with flaky_fetch using fail_times 9, then write one sentence "
        "describing the page.", budget_tokens=30000, max_steps=6)
    run = eng.run(run_id)
    trace(store, run_id, "run 1: exhausted retries -> escalation")
    print(f"status={run['status']}  question={run.get('question')}")

    run = eng.resume(run_id, "Skip that fetch, write the sentence from what you already know.")
    trace(store, run_id, "run 1 resumed after human answer")
    print(f"status={run['status']}")

    out = eng.replay(run_id)
    print(f"\n=== replay of {run_id}: deterministic={out['deterministic']} "
          f"divergences={len(out['divergences'])} new_run={out['run_id']}")
    trace(store, out["run_id"], "replayed run")


if __name__ == "__main__":
    main()
