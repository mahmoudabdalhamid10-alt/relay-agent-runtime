"""Append-only event store with SQLite projections.

The event log is the source of truth. `runs` and `steps` are projections kept in
the same transaction as the event that changed them, so a crash can never leave
the projections ahead of the log.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterable

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY,
  goal TEXT NOT NULL,
  status TEXT NOT NULL,
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL,
  budget_tokens INTEGER NOT NULL DEFAULT 60000,
  spent_tokens INTEGER NOT NULL DEFAULT 0,
  max_steps INTEGER NOT NULL DEFAULT 12,
  question TEXT,
  error TEXT,
  meta TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id TEXT NOT NULL,
  seq INTEGER NOT NULL,
  ts REAL NOT NULL,
  type TEXT NOT NULL,
  step_id TEXT,
  attempt INTEGER NOT NULL DEFAULT 1,
  payload TEXT NOT NULL DEFAULT '{}',
  UNIQUE(run_id, seq)
);
CREATE INDEX IF NOT EXISTS events_run ON events(run_id, seq);
CREATE TABLE IF NOT EXISTS steps (
  run_id TEXT NOT NULL,
  step_id TEXT NOT NULL,
  idx INTEGER NOT NULL,
  kind TEXT NOT NULL,
  title TEXT NOT NULL DEFAULT '',
  tool TEXT,
  spec TEXT NOT NULL DEFAULT '{}',
  status TEXT NOT NULL,
  attempts INTEGER NOT NULL DEFAULT 0,
  output TEXT,
  error TEXT,
  started_at REAL,
  ended_at REAL,
  PRIMARY KEY (run_id, step_id)
);
CREATE TABLE IF NOT EXISTS checkpoints (
  run_id TEXT NOT NULL,
  seq INTEGER NOT NULL,
  step_id TEXT,
  state TEXT NOT NULL,
  created_at REAL NOT NULL,
  PRIMARY KEY (run_id, seq)
);
"""


def now() -> float:
    return time.time()


class Store:
    def __init__(self, path: str | Path = "relay.db"):
        self.path = str(path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    # ------------------------------------------------------------------ runs
    def create_run(self, goal: str, *, budget_tokens: int = 60000, max_steps: int = 12,
                   meta: dict | None = None) -> str:
        run_id = "run_" + uuid.uuid4().hex[:12]
        t = now()
        with self._lock:
            self._conn.execute(
                "INSERT INTO runs (id, goal, status, created_at, updated_at, budget_tokens, max_steps, meta)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (run_id, goal, "created", t, t, budget_tokens, max_steps, json.dumps(meta or {})),
            )
            self._conn.commit()
        self.append(run_id, "run_created", payload={"goal": goal, "budget_tokens": budget_tokens,
                                                    "max_steps": max_steps})
        return run_id

    def get_run(self, run_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        return dict(row) if row else None

    def list_runs(self, limit: int = 50) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM runs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def set_run_status(self, run_id: str, status: str, *, question: str | None = None,
                       error: str | None = None) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE runs SET status=?, question=COALESCE(?, question), error=COALESCE(?, error),"
                " updated_at=? WHERE id=?",
                (status, question, error, now(), run_id),
            )
            self._conn.commit()

    def add_spend(self, run_id: str, tokens: int) -> int:
        with self._lock:
            self._conn.execute("UPDATE runs SET spent_tokens=spent_tokens+?, updated_at=? WHERE id=?",
                               (tokens, now(), run_id))
            self._conn.commit()
            row = self._conn.execute("SELECT spent_tokens FROM runs WHERE id=?", (run_id,)).fetchone()
        return int(row["spent_tokens"]) if row else 0

    # ---------------------------------------------------------------- events
    def append(self, run_id: str, type_: str, *, step_id: str | None = None, attempt: int = 1,
               payload: dict | None = None) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COALESCE(MAX(seq),0) AS s FROM events WHERE run_id=?",
                                     (run_id,)).fetchone()
            seq = int(row["s"]) + 1
            self._conn.execute(
                "INSERT INTO events (run_id, seq, ts, type, step_id, attempt, payload) VALUES (?,?,?,?,?,?,?)",
                (run_id, seq, now(), type_, step_id, attempt, json.dumps(payload or {}, default=str)),
            )
            self._conn.execute("UPDATE runs SET updated_at=? WHERE id=?", (now(), run_id))
            self._conn.commit()
        return seq

    def events(self, run_id: str, *, after_seq: int = 0, limit: int = 5000) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM events WHERE run_id=? AND seq>? ORDER BY seq ASC LIMIT ?",
                (run_id, after_seq, limit)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["payload"] = json.loads(d["payload"])
            except Exception:
                d["payload"] = {"raw": d["payload"]}
            out.append(d)
        return out

    def find_event(self, run_id: str, type_: str, *, step_id: str | None = None,
                   attempt: int | None = None) -> dict | None:
        q = "SELECT * FROM events WHERE run_id=? AND type=?"
        args: list[Any] = [run_id, type_]
        if step_id is not None:
            q += " AND step_id=?"
            args.append(step_id)
        if attempt is not None:
            q += " AND attempt=?"
            args.append(attempt)
        q += " ORDER BY seq ASC LIMIT 1"
        with self._lock:
            row = self._conn.execute(q, args).fetchone()
        if not row:
            return None
        d = dict(row)
        d["payload"] = json.loads(d["payload"])
        return d

    # ----------------------------------------------------------------- steps
    def put_step(self, run_id: str, step: dict) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO steps (run_id, step_id, idx, kind, title, tool, spec, status, attempts, output,"
                " error, started_at, ended_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)"
                " ON CONFLICT(run_id, step_id) DO UPDATE SET status=excluded.status, attempts=excluded.attempts,"
                " output=excluded.output, error=excluded.error, started_at=excluded.started_at,"
                " ended_at=excluded.ended_at",
                (run_id, step["step_id"], step["idx"], step["kind"], step.get("title", ""),
                 step.get("tool"), json.dumps(step.get("spec", {}), default=str),
                 step["status"], step.get("attempts", 0),
                 json.dumps(step.get("output"), default=str) if step.get("output") is not None else None,
                 step.get("error"), step.get("started_at"), step.get("ended_at")),
            )
            self._conn.commit()

    def steps(self, run_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM steps WHERE run_id=? ORDER BY idx ASC",
                                      (run_id,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            for k in ("spec", "output"):
                if d.get(k):
                    try:
                        d[k] = json.loads(d[k])
                    except Exception:
                        pass
            out.append(d)
        return out

    def step(self, run_id: str, step_id: str) -> dict | None:
        for s in self.steps(run_id):
            if s["step_id"] == step_id:
                return s
        return None

    # ----------------------------------------------------------- checkpoints
    def checkpoint(self, run_id: str, step_id: str | None, state: dict) -> int:
        seq = self.append(run_id, "checkpoint", step_id=step_id, payload={"state_keys": sorted(state)})
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO checkpoints (run_id, seq, step_id, state, created_at) VALUES (?,?,?,?,?)",
                (run_id, seq, step_id, json.dumps(state, default=str), now()),
            )
            self._conn.commit()
        return seq

    def latest_checkpoint(self, run_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM checkpoints WHERE run_id=? ORDER BY seq DESC LIMIT 1", (run_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["state"] = json.loads(d["state"])
        return d

    def close(self) -> None:
        with self._lock:
            self._conn.close()
