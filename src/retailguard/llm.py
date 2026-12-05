"""Chat models with tool calling, a record/replay cache, and a spend ledger with a hard ceiling.

Model ids are "provider:model". Only OpenAI is wired (Chat Completions). Prices are USD per 1M tokens
(input, cached input, output), read from https://developers.openai.com/api/docs/pricing on 2026-12-05.
Output tokens include reasoning tokens, as reported by the API.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

PRICES: dict[str, tuple[float, float, float]] = {
    "openai:gpt-4o-mini": (0.15, 0.075, 0.60),
    "openai:gpt-5-nano": (0.05, 0.005, 0.40),
    "openai:gpt-5-mini": (0.25, 0.025, 2.00),
    "openai:gpt-5.6-luna": (0.20, 0.02, 1.20),
    "openai:gpt-6-luna": (0.10, 0.01, 0.50),
}

# gpt-5 models accept reasoning_effort="minimal"; the luna models accept only the default temperature (1)
MINIMAL_REASONING = {"openai:gpt-5-nano", "openai:gpt-5-mini"}
FIXED_TEMPERATURE = {"openai:gpt-6-luna", "openai:gpt-5.6-luna"}

RUNS_DIR = Path(os.environ.get("RG_RUNS_DIR", Path(__file__).resolve().parents[2] / "runs"))


class BudgetExceeded(Exception):
    pass


class UnknownModel(Exception):
    pass


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "arguments": self.arguments}


@dataclass
class Usage:
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    calls: int = 0
    cache_hits: int = 0

    def add(self, other: "Usage") -> None:
        self.input_tokens += other.input_tokens
        self.cached_tokens += other.cached_tokens
        self.output_tokens += other.output_tokens
        self.cost_usd += other.cost_usd
        self.calls += other.calls
        self.cache_hits += other.cache_hits

    def to_dict(self) -> dict[str, Any]:
        return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


@dataclass
class Turn:
    """One model reply: either text, or tool calls (the agent is told to make one call at a time)."""

    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)


def cost(model: str, input_tokens: int, cached_tokens: int, output_tokens: int) -> float:
    if model not in PRICES:
        raise UnknownModel(f"no price for {model!r}; add it to llm.PRICES first")
    pin, pcached, pout = PRICES[model]
    fresh = max(0, input_tokens - cached_tokens)
    return (fresh * pin + cached_tokens * pcached + output_tokens * pout) / 1_000_000


def approx_tokens(obj: Any) -> int:
    return max(1, int(len(json.dumps(obj, ensure_ascii=False)) / 3.5))


# ---------------------------------------------------------------------------- spend ledger
class SpendLedger:
    """Cumulative spend across processes (``runs/spend.json``) with a ceiling checked before every call."""

    def __init__(self, path: Path | None = None, cap_usd: float | None = None) -> None:
        self.path = path or RUNS_DIR / "spend.json"
        self.cap_usd = cap_usd if cap_usd is not None else float(os.environ.get("BUDGET_CAP_USD", "4"))
        self._lock = threading.Lock()
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {"total_usd": 0.0, "by_label": {}}

    @property
    def total(self) -> float:
        return float(self.data["total_usd"])

    def check(self, model: str, est_input: int, max_output: int) -> None:
        worst = cost(model, est_input, 0, max_output)
        if self.total + worst > self.cap_usd:
            raise BudgetExceeded(f"spend ${self.total:.4f} + worst case ${worst:.4f} would pass the ceiling ${self.cap_usd:.2f}")

    def record(self, usd: float, label: str) -> None:
        with self._lock:
            self.data["total_usd"] = round(self.total + usd, 8)
            self.data["by_label"][label] = round(self.data["by_label"].get(label, 0.0) + usd, 8)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data, indent=1))


# ---------------------------------------------------------------------------- cache
class ResponseCache:
    """JSONL cache keyed by the full request. Modes: off | record (read + write) | replay (read only, miss = error)."""

    def __init__(self, mode: str | None = None, path: Path | None = None) -> None:
        self.mode = mode or os.environ.get("LLM_CACHE_MODE", "record")
        self.path = path or RUNS_DIR / "llm_cache.jsonl"
        self._lock = threading.Lock()
        self._data: dict[str, dict] = {}
        if self.mode != "off" and self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self._data[rec["key"]] = rec["value"]

    @staticmethod
    def key(payload: dict[str, Any]) -> str:
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def get(self, key: str) -> dict | None:
        if self.mode == "off":
            return None
        return self._data.get(key)

    def put(self, key: str, value: dict) -> None:
        if self.mode != "record":
            return
        with self._lock:
            self._data[key] = value
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------- models
class ChatModel(Protocol):
    model_id: str

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, *, salt: str = "", label: str = "") -> Turn: ...


class OpenAIChat:
    """Chat Completions with function calling. ``salt`` separates repeated trials in the cache."""

    def __init__(
        self,
        model_id: str,
        *,
        ledger: SpendLedger | None = None,
        cache: ResponseCache | None = None,
        max_output_tokens: int = 1024,
        temperature: float | None = 0.0,
        reasoning_effort: str | None = None,
        client: Any | None = None,
    ) -> None:
        if model_id not in PRICES:
            raise UnknownModel(f"no price for {model_id!r}")
        self.model_id = model_id
        self.model = model_id.split(":", 1)[1]
        self.ledger = ledger or SpendLedger()
        self.cache = cache or ResponseCache()
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort
        self._client = client

    def _params(self) -> dict[str, Any]:
        p: dict[str, Any] = {"model": self.model, "max_completion_tokens": self.max_output_tokens}
        if self.reasoning_effort:  # reasoning models take no temperature
            p["reasoning_effort"] = self.reasoning_effort
        elif self.temperature is not None:
            p["temperature"] = self.temperature
        return p

    def chat(self, messages, tools=None, *, salt: str = "", label: str = "") -> Turn:
        params = self._params()
        payload = {"params": params, "messages": messages, "tools": tools or [], "salt": salt}
        key = ResponseCache.key(payload)
        hit = self.cache.get(key)
        if hit is not None:
            turn = _turn_from_record(hit)
            turn.usage = Usage(calls=1, cache_hits=1)
            return turn
        if self.cache.mode == "replay":
            raise RuntimeError("cache miss in replay mode")
        self.ledger.check(self.model_id, approx_tokens(payload), self.max_output_tokens)
        if self._client is None:
            from openai import OpenAI  # lazy: tests never import the SDK

            self._client = OpenAI()
        kwargs = dict(params, messages=messages)
        if tools:
            kwargs["tools"] = tools
            kwargs["parallel_tool_calls"] = False
        r = None
        for attempt in range(4):
            try:
                r = self._client.chat.completions.create(**kwargs)
                break
            except Exception as exc:  # retry transient provider errors only
                if type(exc).__name__ in {"RateLimitError", "APIConnectionError", "APITimeoutError", "InternalServerError"} and attempt < 3:
                    time.sleep(2 * (attempt + 1))
                    continue
                raise
        msg = r.choices[0].message
        u = r.usage
        cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        usd = cost(self.model_id, u.prompt_tokens, cached, u.completion_tokens)
        self.ledger.record(usd, label or self.model_id)
        record = {
            "content": msg.content,
            "tool_calls": [{"id": tc.id, "name": tc.function.name, "arguments": tc.function.arguments} for tc in (msg.tool_calls or [])],
            "usage": {"input_tokens": u.prompt_tokens, "cached_tokens": cached, "output_tokens": u.completion_tokens, "cost_usd": usd},
        }
        self.cache.put(key, record)
        turn = _turn_from_record(record)
        turn.usage = Usage(u.prompt_tokens, cached, u.completion_tokens, usd, calls=1)
        return turn


class OpenAIResponses(OpenAIChat):
    """Responses API with function tools: needed for models (gpt-6-luna) that reason and do not accept tools with
    reasoning in Chat Completions. Chat-style messages are converted to Responses input items; ``store=False``, so
    reasoning items are not carried between turns (each turn is stateless, as with Chat Completions)."""

    def __init__(self, model_id: str, *, reasoning_effort: str | None = None, **kw: Any) -> None:
        super().__init__(model_id, temperature=None, **kw)
        self.effort = reasoning_effort

    @staticmethod
    def _convert(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
        instructions, items = "", []
        for m in messages:
            role = m["role"]
            if role == "system":
                instructions += (m.get("content") or "") + "\n"
            elif role == "user":
                items.append({"role": "user", "content": m.get("content") or ""})
            elif role == "assistant":
                if m.get("content"):
                    items.append({"role": "assistant", "content": m["content"]})
                for tc in m.get("tool_calls") or []:
                    items.append({"type": "function_call", "call_id": tc["id"], "name": tc["function"]["name"], "arguments": tc["function"]["arguments"]})
            elif role == "tool":
                items.append({"type": "function_call_output", "call_id": m["tool_call_id"], "output": m.get("content") or ""})
        return instructions.strip(), items

    def chat(self, messages, tools=None, *, salt: str = "", label: str = "") -> Turn:
        params = {"model": self.model, "max_output_tokens": self.max_output_tokens, "api": "responses", "effort": self.effort}
        payload = {"params": params, "messages": messages, "tools": tools or [], "salt": salt}
        key = ResponseCache.key(payload)
        hit = self.cache.get(key)
        if hit is not None:
            turn = _turn_from_record(hit)
            turn.usage = Usage(calls=1, cache_hits=1)
            return turn
        if self.cache.mode == "replay":
            raise RuntimeError("cache miss in replay mode")
        self.ledger.check(self.model_id, approx_tokens(payload), self.max_output_tokens)
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI()
        instructions, items = self._convert(messages)
        kwargs: dict[str, Any] = {"model": self.model, "input": items, "max_output_tokens": self.max_output_tokens, "store": False}
        if instructions:
            kwargs["instructions"] = instructions
        if tools:
            kwargs["tools"] = [{"type": "function", "name": t["function"]["name"], "description": t["function"]["description"],
                                "parameters": t["function"]["parameters"]} for t in tools]
            kwargs["parallel_tool_calls"] = False
        if self.effort:
            kwargs["reasoning"] = {"effort": self.effort}
        r = None
        for attempt in range(4):
            try:
                r = self._client.responses.create(**kwargs)
                break
            except Exception as exc:
                if type(exc).__name__ in {"RateLimitError", "APIConnectionError", "APITimeoutError", "InternalServerError"} and attempt < 3:
                    time.sleep(2 * (attempt + 1))
                    continue
                raise
        calls = [{"id": it.call_id, "name": it.name, "arguments": it.arguments} for it in r.output if getattr(it, "type", "") == "function_call"]
        u = r.usage
        cached = getattr(getattr(u, "input_tokens_details", None), "cached_tokens", 0) or 0
        usd = cost(self.model_id, u.input_tokens, cached, u.output_tokens)
        self.ledger.record(usd, label or self.model_id)
        record = {"content": (r.output_text or None) if not calls else None, "tool_calls": calls,
                  "usage": {"input_tokens": u.input_tokens, "cached_tokens": cached, "output_tokens": u.output_tokens, "cost_usd": usd}}
        self.cache.put(key, record)
        turn = _turn_from_record(record)
        turn.usage = Usage(u.input_tokens, cached, u.output_tokens, usd, calls=1)
        return turn


RESPONSES_MODELS = {"openai:gpt-6-luna", "openai:gpt-5.6-luna"}


def _turn_from_record(rec: dict[str, Any]) -> Turn:
    calls = []
    for tc in rec.get("tool_calls") or []:
        raw = tc["arguments"]
        try:
            args = json.loads(raw) if isinstance(raw, str) else dict(raw)
        except json.JSONDecodeError:
            args = {"__invalid_json__": raw}
        calls.append(ToolCall(tc["id"], tc["name"], args, raw if isinstance(raw, str) else json.dumps(raw)))
    return Turn(rec.get("content"), calls)


def make_model(model_id: str, role: str, ledger: SpendLedger | None = None, cache: ResponseCache | None = None) -> "OpenAIChat":
    """Factory with role defaults: the agent and the verifier at temperature 0; gpt-5 models with minimal reasoning."""
    reasoning = "minimal" if model_id in MINIMAL_REASONING else None
    max_out = {"agent": 1024, "user": 512, "verifier": 400}.get(role, 1024)
    if reasoning or model_id in FIXED_TEMPERATURE:
        max_out += 1024  # room for reasoning tokens
    fixed = reasoning or model_id in FIXED_TEMPERATURE
    temp = None if fixed else (1.0 if role == "user" else 0.0)
    if model_id in RESPONSES_MODELS:
        return OpenAIResponses(model_id, ledger=ledger, cache=cache, max_output_tokens=max_out + 2048)
    return OpenAIChat(model_id, ledger=ledger, cache=cache, max_output_tokens=max_out, temperature=temp, reasoning_effort=reasoning)


def load_dotenv(path: Path | None = None) -> None:
    """Minimal .env reader (KEY=VALUE lines); existing environment variables win."""
    p = path or Path(__file__).resolve().parents[2] / ".env"
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
