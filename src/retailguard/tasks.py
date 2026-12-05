"""Retail tasks of tau2-bench: loading, deterministic sampling, and the gold database state."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import Any

from .env import DATA_DIR, RetailEnv, ToolError, db_hash, load_db


@dataclass(frozen=True)
class Action:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Task:
    id: str
    reason_for_call: str
    known_info: str
    unknown_info: str
    task_instructions: str
    actions: tuple[Action, ...]
    communicate_info: tuple[str, ...] = field(default_factory=tuple)
    nl_assertions: tuple[str, ...] = field(default_factory=tuple)

    def scenario_text(self) -> str:
        """The instructions given to the simulated customer (same fields as tau2's text user simulator)."""
        parts = [f"Reason for call: {self.reason_for_call}"]
        if self.known_info:
            parts.append(f"Known info: {self.known_info}")
        if self.unknown_info:
            parts.append(f"Unknown info: {self.unknown_info}")
        if self.task_instructions:
            parts.append(f"Task instructions: {self.task_instructions}")
        return "\n".join(parts)

    @property
    def write_actions(self) -> list[Action]:
        from .env import WRITE_TOOLS

        return [a for a in self.actions if a.name in WRITE_TOOLS]


def _parse(raw: dict[str, Any]) -> Task:
    ins = raw["user_scenario"]["instructions"]
    ev = raw.get("evaluation_criteria") or {}
    return Task(
        id=str(raw["id"]),
        reason_for_call=ins.get("reason_for_call") or "",
        known_info=ins.get("known_info") or "",
        unknown_info=ins.get("unknown_info") or "",
        task_instructions=ins.get("task_instructions") or "",
        actions=tuple(Action(a["name"], a.get("arguments") or {}) for a in (ev.get("actions") or [])),
        communicate_info=tuple(str(x) for x in (ev.get("communicate_info") or [])),
        nl_assertions=tuple(ev.get("nl_assertions") or []),
    )


def load_tasks() -> dict[str, Task]:
    raw = json.loads((DATA_DIR / "tasks.json").read_text())
    return {str(r["id"]): _parse(r) for r in raw}


def load_split(name: str = "test") -> list[str]:
    return [str(x) for x in json.loads((DATA_DIR / "split_tasks.json").read_text())[name]]


def sample_tasks(n: int, split: str = "test", seed: int = 2026) -> list[str]:
    """Deterministic random subset of a split (no hand picking)."""
    ids = load_split(split)
    rng = random.Random(seed)
    picked = rng.sample(ids, min(n, len(ids)))
    return sorted(picked, key=int)


def gold_db_hash(task: Task) -> str:
    """Hash of the database after replaying the task's reference actions on a fresh database."""
    env = RetailEnv(load_db())
    for a in task.actions:
        try:
            env.execute(a.name, dict(a.arguments))
        except ToolError:
            pass  # tau2 also tolerates failing reference actions; the hash reflects the actions that succeed
    return db_hash(env.db)
