"""OpenAI-compatible LLM client with retries, JSON repair and token accounting.

Only three things live here: a narrow `complete()` interface, honest failure
reporting, and deterministic behaviour under replay (the ReplayLLM subclass).
"""
from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable


class LLMError(RuntimeError):
    def __init__(self, message: str, *, retryable: bool = False, status: int | None = None):
        super().__init__(message)
        self.retryable = retryable
        self.status = status


@dataclass
class LLMResult:
    text: str
    tokens: int = 0
    model: str = ""
    latency_ms: int = 0
    attempts: int = 1
    raw: dict = field(default_factory=dict)


class LLM:
    """Minimal client for any OpenAI-compatible /chat/completions endpoint."""

    def __init__(self, *, base: str | None = None, key: str | None = None,
                 model: str | None = None, timeout: float = 60.0, max_retries: int = 4,
                 sleep: Callable[[float], None] = time.sleep):
        self.base = (base or os.environ.get("RELAY_LLM_BASE") or "").rstrip("/")
        self.key = key or os.environ.get("RELAY_LLM_KEY") or ""
        self.model = model or os.environ.get("RELAY_LLM_MODEL") or "gpt-4o-mini"
        self.timeout = timeout
        self.max_retries = max_retries
        self._sleep = sleep

    # ------------------------------------------------------------------ core
    def complete(self, messages: list[dict], *, json_mode: bool = False,
                 temperature: float = 0.2, max_tokens: int = 1200) -> LLMResult:
        import httpx

        if not self.base or not self.key:
            raise LLMError("LLM is not configured (RELAY_LLM_BASE / RELAY_LLM_KEY)", retryable=False)

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        last: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            started = time.time()
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    r = client.post(f"{self.base}/chat/completions",
                                    headers={"Authorization": f"Bearer {self.key}",
                                             "Content-Type": "application/json"},
                                    json=payload)
                if r.status_code in (429, 500, 502, 503, 504):
                    raise LLMError(f"HTTP {r.status_code}: {r.text[:200]}", retryable=True,
                                   status=r.status_code)
                if r.status_code >= 400:
                    raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}", retryable=False,
                                   status=r.status_code)
                data = r.json()
                text = (data.get("choices") or [{}])[0].get("message", {}).get("content", "") or ""
                usage = data.get("usage") or {}
                tokens = int(usage.get("total_tokens") or 0)
                return LLMResult(text=text, tokens=tokens, model=data.get("model", self.model),
                                 latency_ms=int((time.time() - started) * 1000), attempts=attempt,
                                 raw=data)
            except LLMError as e:
                last = e
                if not e.retryable or attempt == self.max_retries:
                    raise
            except Exception as e:  # network, timeout, bad JSON
                last = e
                if attempt == self.max_retries:
                    raise LLMError(f"{type(e).__name__}: {e}", retryable=True) from e
            # exponential backoff with jitter, capped
            delay = min(8.0, (2 ** (attempt - 1)) * 0.5) * (0.75 + random.random() * 0.5)
            self._sleep(delay)
        raise LLMError(str(last) if last else "unknown LLM failure", retryable=True)

    def json_complete(self, messages: list[dict], *, schema_hint: str, temperature: float = 0.2,
                      max_tokens: int = 1200) -> tuple[dict, LLMResult]:
        """Ask for JSON, validate it parses, and repair once with the parse error attached."""
        res = self.complete(messages, json_mode=True, temperature=temperature, max_tokens=max_tokens)
        try:
            return _loads(res.text), res
        except ValueError as e:
            repair = messages + [
                {"role": "assistant", "content": res.text[:2000]},
                {"role": "user", "content": f"That was not valid JSON ({e}). Reply with valid JSON only, "
                                            f"matching this shape:\n{schema_hint}"},
            ]
            res2 = self.complete(repair, json_mode=True, temperature=0.0, max_tokens=max_tokens)
            res2.tokens += res.tokens
            res2.attempts += res.attempts
            return _loads(res2.text), res2


def _loads(text: str) -> dict:
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.lstrip().startswith("json"):
            text = text.lstrip()[4:]
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in response")
    return json.loads(text[start:end + 1])


class ReplayLLM(LLM):
    """Serves recorded responses instead of calling the network.

    A missing recording is a divergence: the run is not reproducible, and we say so
    rather than silently calling a live model.
    """

    def __init__(self, lookup: Callable[[str, int], dict | None]):
        super().__init__(base="replay://", key="replay", model="recorded")
        self._lookup = lookup
        self.calls: list[dict] = []

    def complete(self, messages: list[dict], *, json_mode: bool = False,
                 temperature: float = 0.2, max_tokens: int = 1200) -> LLMResult:
        step_id = getattr(self, "current_step", "")
        attempt = getattr(self, "current_attempt", 1)
        rec = self._lookup(step_id, attempt)
        self.calls.append({"step_id": step_id, "attempt": attempt, "found": bool(rec)})
        if not rec:
            raise LLMError(f"replay divergence: no recorded LLM response for {step_id}#{attempt}",
                           retryable=False)
        return LLMResult(text=rec.get("text", ""), tokens=int(rec.get("tokens") or 0),
                         model=rec.get("model", "recorded"), latency_ms=0, attempts=1)
