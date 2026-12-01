"""Tool registry: schema-checked args, timeouts, retries, idempotency, circuit breaker.

A tool is a plain callable plus a declarative policy. The engine never calls a
tool directly; it goes through `Registry.invoke`, which owns the failure
behaviour so every tool fails the same, inspectable way.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


class ToolError(RuntimeError):
    def __init__(self, message: str, *, retryable: bool = True):
        super().__init__(message)
        self.retryable = retryable


@dataclass
class ToolSpec:
    name: str
    description: str
    args: dict[str, str]
    required: list[str]
    fn: Callable[..., Any]
    side_effects: bool = False
    max_attempts: int = 3
    timeout_s: float = 20.0


@dataclass
class ToolResult:
    ok: bool
    value: Any = None
    error: str | None = None
    attempts: int = 0
    duration_ms: int = 0
    idempotency_key: str | None = None
    deduplicated: bool = False


_TYPE_CHECK = {
    "string": lambda v: isinstance(v, str),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
}


class Registry:
    def __init__(self, out_dir: str | Path = "data/out"):
        self._tools: dict[str, ToolSpec] = {}
        self._failures: dict[str, int] = {}
        self._done: dict[str, Any] = {}
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.breaker_threshold = 3

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def describe(self) -> list[dict]:
        return [{"name": s.name, "description": s.description, "args": s.args,
                 "required": s.required, "side_effects": s.side_effects}
                for s in self._tools.values()]

    def validate(self, name: str, args: dict) -> None:
        spec = self._tools.get(name)
        if not spec:
            raise ToolError(f"unknown tool '{name}'", retryable=False)
        if not isinstance(args, dict):
            raise ToolError("tool args must be an object", retryable=False)
        missing = [k for k in spec.required if k not in args]
        if missing:
            raise ToolError(f"missing required args: {', '.join(missing)}", retryable=False)
        unknown = [k for k in args if k not in spec.args]
        if unknown:
            raise ToolError(f"unexpected args: {', '.join(unknown)}", retryable=False)
        for k, v in args.items():
            check = _TYPE_CHECK.get(spec.args[k])
            if check and not check(v):
                raise ToolError(f"arg '{k}' must be {spec.args[k]}", retryable=False)

    def invoke(self, name: str, args: dict, *, idempotency_key: str | None = None,
               sleep: Callable[[float], None] = time.sleep) -> ToolResult:
        spec = self._tools.get(name)
        started = time.time()
        try:
            self.validate(name, args)
        except ToolError as e:
            return ToolResult(ok=False, error=str(e), attempts=0,
                              duration_ms=int((time.time() - started) * 1000))

        if self._failures.get(name, 0) >= self.breaker_threshold:
            return ToolResult(ok=False, attempts=0, duration_ms=0,
                              error=f"circuit open for '{name}' after "
                                    f"{self.breaker_threshold} consecutive failures")

        if spec.side_effects and idempotency_key and idempotency_key in self._done:
            return ToolResult(ok=True, value=self._done[idempotency_key], attempts=0, duration_ms=0,
                              idempotency_key=idempotency_key, deduplicated=True)

        attempts = 0
        last: str | None = None
        while attempts < max(1, spec.max_attempts):
            attempts += 1
            try:
                value = spec.fn(**args)
                self._failures[name] = 0
                if spec.side_effects and idempotency_key:
                    self._done[idempotency_key] = value
                return ToolResult(ok=True, value=value, attempts=attempts,
                                  duration_ms=int((time.time() - started) * 1000),
                                  idempotency_key=idempotency_key)
            except ToolError as e:
                last = str(e)
                if not e.retryable:
                    break
            except Exception as e:
                last = f"{type(e).__name__}: {e}"
            if attempts < spec.max_attempts:
                sleep(min(4.0, 0.4 * (2 ** (attempts - 1))))
        self._failures[name] = self._failures.get(name, 0) + 1
        return ToolResult(ok=False, error=last or "tool failed", attempts=attempts,
                          duration_ms=int((time.time() - started) * 1000),
                          idempotency_key=idempotency_key)


def _http_fetch(url: str) -> dict:
    import httpx

    if not re.match(r"^https?://", url or ""):
        raise ToolError("url must start with http:// or https://", retryable=False)
    try:
        with httpx.Client(timeout=15.0, follow_redirects=True,
                          headers={"User-Agent": "Relay/0.1"}) as c:
            r = c.get(url)
    except Exception as e:
        raise ToolError(f"fetch failed: {type(e).__name__}", retryable=True)
    if r.status_code >= 500:
        raise ToolError(f"HTTP {r.status_code} from {url}", retryable=True)
    if r.status_code >= 400:
        raise ToolError(f"HTTP {r.status_code} from {url}", retryable=False)
    html = r.text
    title = ""
    m = re.search(r"(?is)<title[^>]*>(.*?)</title>", html)
    if m:
        title = re.sub(r"\s+", " ", m.group(1)).strip()
    text = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", html)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return {"url": str(r.url), "status": r.status_code, "title": title, "text": text[:6000],
            "bytes": len(html)}


def _flaky_fetch(url: str, fail_times: int = 2) -> dict:
    key = f"flaky::{url}"
    seen = _flaky_fetch.state.get(key, 0)
    _flaky_fetch.state[key] = seen + 1
    if seen < fail_times:
        raise ToolError(f"upstream 503 (injected failure {seen + 1}/{fail_times})", retryable=True)
    return {"url": url, "status": 200, "title": "Recovered after retries",
            "text": "This page only became reachable after the retry policy kicked in."}


_flaky_fetch.state = {}


def _calculator(expression: str) -> dict:
    if not re.match(r"^[0-9+\-*/(). %]+$", expression or ""):
        raise ToolError("expression may only contain numbers and + - * / ( ) %", retryable=False)
    try:
        value = eval(expression, {"__builtins__": {}}, {})  # noqa: S307 - charset-restricted above
    except Exception as e:
        raise ToolError(f"bad expression: {e}", retryable=False)
    return {"expression": expression, "value": value}


def _write_file(out_dir: Path):
    def inner(path: str, content: str) -> dict:
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", path)[:80] or "brief.md"
        target = (out_dir / safe).resolve()
        if target.parent != out_dir.resolve():
            raise ToolError("path escapes the output directory", retryable=False)
        target.write_text(content, encoding="utf-8")
        return {"path": str(target), "bytes": len(content.encode("utf-8"))}
    return inner


def _clock() -> dict:
    return {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def default_registry(out_dir: str | Path = "data/out") -> Registry:
    reg = Registry(out_dir)
    reg.register(ToolSpec("http_fetch", "Fetch a public web page and return its readable text.",
                          {"url": "string"}, ["url"], _http_fetch))
    reg.register(ToolSpec("flaky_fetch",
                          "Demo tool that fails a few times before succeeding (shows the retry policy).",
                          {"url": "string", "fail_times": "integer"}, ["url"], _flaky_fetch))
    reg.register(ToolSpec("calculator", "Evaluate a small arithmetic expression.",
                          {"expression": "string"}, ["expression"], _calculator))
    reg.register(ToolSpec("write_file", "Write a text file into the run output directory.",
                          {"path": "string", "content": "string"}, ["path", "content"],
                          _write_file(Path(out_dir)), side_effects=True, max_attempts=2))
    reg.register(ToolSpec("clock", "Current UTC time.", {}, [], _clock))
    return reg
