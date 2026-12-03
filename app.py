"""Relay web app: run list, live timeline, step inspector, escalation, replay."""
from __future__ import annotations

import os
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from relay.engine import Engine
from relay.env import load_env
from relay.llm import LLM
from relay.store import Store
from relay.tools import default_registry

ROOT = Path(__file__).resolve().parent
load_env()

DB = os.environ.get("RELAY_DB", str(ROOT / "data" / "relay.db"))
Path(DB).parent.mkdir(parents=True, exist_ok=True)
store = Store(DB)
engine = Engine(store, LLM(), default_registry(ROOT / "data" / "out"))

app = FastAPI(title="Relay", version="0.1.0")
_busy: dict[str, bool] = {}
_lock = threading.Lock()


class GoalIn(BaseModel):
    goal: str
    budget_tokens: int = 40000
    max_steps: int = 8


class AnswerIn(BaseModel):
    answer: str


def _background(run_id: str, answer: str | None = None) -> None:
    def work():
        try:
            if answer is None:
                engine.run(run_id)
            else:
                engine.resume(run_id, answer)
        except Exception as e:  # never leave a run silently stuck
            store.append(run_id, "engine_error", payload={"error": f"{type(e).__name__}: {e}"})
            store.set_run_status(run_id, "failed", error=str(e))
        finally:
            with _lock:
                _busy.pop(run_id, None)
    with _lock:
        _busy[run_id] = True
    threading.Thread(target=work, daemon=True).start()


def _seed_demo() -> None:
    """Fill an empty database with a worked example so the first screen is never blank.

    Runs the same story as scripts/demo.py: a flaky tool exhausts its retries, the run
    escalates, a human answer resumes it, and a replay confirms it is deterministic.
    These are real runs through the real engine, labelled as a demo in the goal text.
    """
    try:
        if store.list_runs(1) or os.environ.get("RELAY_NO_SEED"):
            return
        ok = store.create_run(
            "Demo 1: fetch https://example.com and write one sentence describing the page.",
            budget_tokens=30000, max_steps=6)
        engine.run(ok)
        rid = store.create_run(
            "Demo 2: fetch https://example.com with flaky_fetch using fail_times 9, then write "
            "one sentence describing the page.", budget_tokens=30000, max_steps=6)
        run = engine.run(rid)
        if run.get("status") == "awaiting_human":
            engine.resume(rid, "Skip that fetch, write the sentence from what you already know.")
        engine.replay(rid)
    except Exception as e:  # seeding must never stop the app from starting
        print(f"seed skipped: {type(e).__name__}: {e}")


@app.on_event("startup")
def _startup() -> None:
    threading.Thread(target=_seed_demo, daemon=True).start()


@app.get("/healthz")
def healthz():
    return {"ok": True, "runs": len(store.list_runs(200))}


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/tools")
def tools():
    return {"tools": engine.registry.describe()}


@app.get("/api/runs")
def runs():
    out = []
    for r in store.list_runs(60):
        out.append({"id": r["id"], "goal": r["goal"], "status": r["status"],
                    "created_at": r["created_at"], "spent_tokens": r["spent_tokens"],
                    "budget_tokens": r["budget_tokens"],
                    "meta": r.get("meta") or "{}"})
    return {"runs": out}


@app.post("/api/runs")
def create_run(body: GoalIn):
    goal = (body.goal or "").strip()
    if len(goal) < 8:
        raise HTTPException(400, "goal is too short")
    run_id = store.create_run(goal, budget_tokens=max(5000, body.budget_tokens),
                              max_steps=max(2, min(12, body.max_steps)))
    _background(run_id)
    return {"run_id": run_id}


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    run = store.get_run(run_id)
    if not run:
        raise HTTPException(404, "no such run")
    with _lock:
        busy = bool(_busy.get(run_id))
    return {"run": run, "steps": store.steps(run_id),
            "events": store.events(run_id), "busy": busy}


@app.post("/api/runs/{run_id}/answer")
def answer(run_id: str, body: AnswerIn):
    run = store.get_run(run_id)
    if not run:
        raise HTTPException(404, "no such run")
    if run["status"] != "awaiting_human":
        raise HTTPException(409, f"run is {run['status']}, not awaiting a human")
    if not body.answer.strip():
        raise HTTPException(400, "answer is empty")
    _background(run_id, body.answer)
    return {"ok": True}


@app.post("/api/runs/{run_id}/replay")
def replay(run_id: str):
    run = store.get_run(run_id)
    if not run:
        raise HTTPException(404, "no such run")
    try:
        result = engine.replay(run_id)
    except Exception as e:
        raise HTTPException(400, f"{type(e).__name__}: {e}")
    return JSONResponse(result)


@app.get("/api/runs/{run_id}/export")
def export(run_id: str):
    run = store.get_run(run_id)
    if not run:
        raise HTTPException(404, "no such run")
    return {"run": run, "steps": store.steps(run_id), "events": store.events(run_id)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8090")))
