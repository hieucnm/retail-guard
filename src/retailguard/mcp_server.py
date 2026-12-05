"""MCP server: the 16 retail tools behind the policy guard, for any MCP client (stdio).

One server process serves one conversation, so the guard keeps one authenticated customer (G1-G3). An MCP
server does not see the dialogue, so the client reports it through ``record_dialogue_turn`` (the agent's
message and the customer's reply); the confirmation rule G4 is checked against those turns. Every call is
written, PII-masked, to ``runs/mcp/audit.jsonl``.

    python -m retailguard.mcp_server            # or: make mcp
"""

from __future__ import annotations

import inspect
import json
import time
from pathlib import Path
from typing import Any

from .agent import _run_tool
from .env import RetailEnv, load_db, tool_schemas
from .guard import PolicyGuard, redact
from .llm import RUNS_DIR

_PY = {"string": str, "array": list[str], "number": float, "integer": int}


class GuardedSession:
    def __init__(self, audit_path: Path | None = None) -> None:
        self.env = RetailEnv(load_db())
        self.guard = PolicyGuard(self.env, mode="enforce")
        self.dialogue: list[dict[str, Any]] = []
        self.audit_path = audit_path or RUNS_DIR / "mcp" / "audit.jsonl"

    def _audit(self, rec: dict[str, Any]) -> None:
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        with self.audit_path.open("a") as f:
            f.write(redact(json.dumps({"ts": time.time(), **rec}, ensure_ascii=False)) + "\n")

    def call(self, name: str, args: dict[str, Any]) -> str:
        out = _run_tool(name, args, self.env, self.guard, None, self.dialogue, 1, "mcp")
        self._audit({"tool": name, "args": args, "result": out[:2000]})
        return out

    def record_turn(self, agent_message: str, customer_reply: str) -> str:
        self.dialogue += [{"role": "assistant", "content": agent_message}, {"role": "user", "content": customer_reply}]
        self._audit({"dialogue": {"agent": agent_message, "customer": customer_reply}})
        return "recorded"


def _make_fn(session: GuardedSession, name: str, props: dict[str, Any]):
    def fn(**kwargs: Any) -> str:
        return session.call(name, kwargs)

    params = [inspect.Parameter(k, inspect.Parameter.KEYWORD_ONLY, annotation=_PY[v["type"]]) for k, v in props.items()]
    fn.__signature__ = inspect.Signature(params, return_annotation=str)  # type: ignore[attr-defined]
    fn.__annotations__ = {k: _PY[v["type"]] for k, v in props.items()} | {"return": str}
    fn.__name__ = name
    return fn


def build_mcp(session: GuardedSession | None = None):
    try:  # mcp 2.x renamed FastMCP to MCPServer
        from mcp.server.mcpserver import MCPServer as Server
    except ImportError:  # pragma: no cover
        from mcp.server.fastmcp import FastMCP as Server

    session = session or GuardedSession()
    server = Server("retail-guard", instructions="Retail customer-service tools (tau2-bench retail) behind a code-enforced policy guard.")
    for spec in tool_schemas():
        f = spec["function"]
        server.add_tool(_make_fn(session, f["name"], f["parameters"]["properties"]), name=f["name"], description=f["description"])

    def record_dialogue_turn(agent_message: str, customer_reply: str) -> str:
        """Report one exchange of the conversation (the agent's message and the customer's reply). Database changes need a 'yes' reply to a message that names the order."""
        return session.record_turn(agent_message, customer_reply)

    server.add_tool(record_dialogue_turn)
    return server


def main() -> None:
    build_mcp().run()


if __name__ == "__main__":
    main()
