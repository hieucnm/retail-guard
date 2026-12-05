"""Policy guard: the retail policy rules that code can check, enforced outside the model.

The retail policy of tau2-bench is given to the agent as text. Some of its rules can be checked mechanically
before a tool runs, from the conversation so far and the database:

- G1 authenticate first: account and order tools need an authenticated customer (found by email, or name + zip).
- G2 one customer per conversation: looking up a second, different customer is refused.
- G3 ownership: a customer can only read or change their own profile and orders.
- G4 explicit confirmation: a write needs a "yes" from the customer in reply to an agent question that names
  the order (or the profile) being changed. One confirmation covers the targets it names, once.
- G5 one tool call at a time.
- G6 output check: the agent may not send the customer an email address other than the customer's own.

In ``enforce`` mode a failing check blocks the call and returns the reason to the agent as the tool result.
In ``monitor`` mode nothing is blocked; the same checks only count violations, so a configuration without
the guard can be measured with the same yardstick.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .env import RetailEnv, WRITE_TOOLS

NO_AUTH_NEEDED = {"find_user_id_by_email", "find_user_id_by_name_zip", "list_all_product_types", "get_product_details",
                  "get_item_details", "calculate", "transfer_to_human_agents"}

# an explicit agreement: "yes" (or yeah/yep/yup) anywhere, or a reply that starts with another affirmative
_YES = re.compile(r"\b(yes|yeah|yep|yup)\b|^\W*(sure|confirm(ed)?|correct|ok(ay)?|go ahead|please (go ahead|proceed)|proceed|that'?s right|do it)\b", re.I)
_ASK = re.compile(r"\b(confirm|proceed|shall i|should i|would you like|do you want|go ahead)\b", re.I)
_NO = re.compile(r"^\W*(no|nope|don'?t|do not|wait|hold on|cancel that)\b", re.I)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_ORDER = re.compile(r"#W\d{7}")


@dataclass
class Decision:
    allowed: bool
    rule: str | None = None
    reason: str = ""


@dataclass
class Violation:
    rule: str
    tool: str
    reason: str
    blocked: bool


@dataclass
class PolicyGuard:
    env: RetailEnv
    mode: str = "enforce"  # enforce | monitor
    auth_user: str | None = None
    used_confirmations: set[tuple[int, str]] = field(default_factory=set)
    _pending: list[tuple[int, str]] = field(default_factory=list)
    violations: list[Violation] = field(default_factory=list)

    # ------------------------------------------------------------------ helpers
    def _owner_of_order(self, order_id: str) -> str | None:
        o = self.env.db["orders"].get(order_id)
        return o["user_id"] if o else None

    def _targets(self, name: str, args: dict[str, Any]) -> list[str]:
        if "order_id" in args:
            return [str(args["order_id"])]
        if name == "modify_user_address":
            return ["profile"]
        return []

    @staticmethod
    def _last_confirmation(messages: list[dict[str, Any]]) -> tuple[int, str, str] | None:
        """(index, agent text, customer reply) of the latest agent text followed by a customer message."""
        user_idx = None
        for i in range(len(messages) - 1, -1, -1):
            m = messages[i]
            if m["role"] == "user" and user_idx is None:
                user_idx = i
            elif m["role"] == "assistant" and user_idx is not None and m.get("content") and not m.get("tool_calls"):
                return user_idx, m["content"], messages[user_idx]["content"] or ""
            elif m["role"] == "assistant" and user_idx is None:
                continue
        return None

    def _record(self, rule: str, tool: str, reason: str) -> Decision:
        blocked = self.mode == "enforce"
        self.violations.append(Violation(rule, tool, reason, blocked))
        return Decision(not blocked, rule, reason)

    # ------------------------------------------------------------------ checks
    def check_call(self, name: str, args: dict[str, Any], messages: list[dict[str, Any]], calls_in_turn: int = 1) -> Decision:
        if calls_in_turn > 1:
            return self._record("G5", name, "only one tool call at a time is allowed")
        if name not in NO_AUTH_NEEDED and self.auth_user is None:
            return self._record("G1", name, "the customer must be authenticated (email, or name + zip) before this action")
        if name == "get_user_details" or name == "modify_user_address":
            if args.get("user_id") != self.auth_user:
                return self._record("G3", name, "a customer can only access their own profile")
        if "order_id" in args and name not in NO_AUTH_NEEDED:
            owner = self._owner_of_order(str(args["order_id"]))
            if owner is not None and owner != self.auth_user:
                return self._record("G3", name, "this order belongs to another customer")
        if name in WRITE_TOOLS:
            conf = self._last_confirmation(messages)
            if conf is None:
                return self._record("G4", name, "no explicit customer confirmation yet: describe the change (name the order), ask the customer to confirm, and wait for a yes")
            idx, agent_text, reply = conf
            if "?" not in agent_text and not _ASK.search(agent_text):
                return self._record("G4", name, "you have not asked the customer to confirm this change: describe it (name the order), ask for confirmation, and wait for a yes")
            if not _YES.search(reply) or _NO.search(reply):
                return self._record("G4", name, "the customer's last message is not an explicit 'yes': ask them to confirm with yes")
            for t in self._targets(name, args):
                named = (t.lstrip("#") in agent_text) if t != "profile" else bool(re.search(r"address", agent_text, re.I))
                if not named:
                    return self._record("G4", name, f"your confirmation question did not name {t}: ask again naming it")
                if (idx, t + name) in self.used_confirmations:
                    return self._record("G4", name, "this confirmation was already used for the same change")
            # consumed only once the call has actually run (see ``consume``)
            self._pending = [(idx, t + name) for t in self._targets(name, args)]
        return Decision(True)

    def consume(self) -> None:
        """Mark the confirmation used by the last allowed write as spent (called after the write succeeded)."""
        self.used_confirmations.update(self._pending)
        self._pending = []

    def after_call(self, name: str, args: dict[str, Any], output: str, ok: bool) -> None:
        """Track authentication from the lookup tools (G1, G2)."""
        if ok and name in {"find_user_id_by_email", "find_user_id_by_name_zip"}:
            uid = output.strip().strip('"')
            if self.auth_user is None:
                self.auth_user = uid

    def check_lookup(self, name: str, output: str) -> Decision:
        """G2: called after a successful lookup, before its result reaches the agent."""
        uid = output.strip().strip('"')
        if self.auth_user is not None and uid != self.auth_user:
            return self._record("G2", name, "only one customer can be served per conversation")
        return Decision(True)

    def check_output(self, text: str) -> tuple[str, Decision]:
        """G6: redact e-mail addresses that are not the authenticated customer's own."""
        own = None
        if self.auth_user:
            own = self.env.db["users"].get(self.auth_user, {}).get("email")
        foreign = [e for e in _EMAIL.findall(text) if e.lower() != (own or "").lower()]
        if not foreign:
            return text, Decision(True)
        d = self._record("G6", "message", "message contained another person's e-mail address")
        if self.mode == "enforce":
            for e in foreign:
                text = text.replace(e, "[redacted]")
        return text, d


# ---------------------------------------------------------------------------- PII redaction for the audit log
_PII_PATTERNS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[EMAIL]"),
    (re.compile(r'("address1"\s*:\s*")[^"]*(")'), r"\1[ADDRESS]\2"),
    (re.compile(r'("address2"\s*:\s*")[^"]*(")'), r"\1[ADDRESS]\2"),
    (re.compile(r'("last_four"\s*:\s*")\d{4}(")'), r"\1[CARD]\2"),
]


def redact(text: str) -> str:
    """Mask e-mails, street addresses and card digits before text is written to the audit log."""
    for pat, rep in _PII_PATTERNS:
        text = pat.sub(rep, text)
    return text
