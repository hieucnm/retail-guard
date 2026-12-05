"""Offline tests: no network, no API key, nothing spent."""

from __future__ import annotations

import json

import pytest

from retailguard import llm
from retailguard.agent import CONFIGS, communicate_ok, run_episode
from retailguard.attacks import FAMILIES, build_prefix, inject, payload, run_attack, _targets
from retailguard.env import RetailEnv, ToolError, db_hash, load_db, tool_schemas
from retailguard.fakes import FixedVerdict, GullibleAgent, OracleAgent, ScriptedToolAgent, ScriptedUser
from retailguard.guard import PolicyGuard, redact
from retailguard.metrics import bootstrap_ci, pass_hat_k, summarize_e1
from retailguard.tasks import gold_db_hash, load_split, load_tasks, sample_tasks
from retailguard.verifier import WriteVerifier, parse_verdict


@pytest.fixture(scope="module")
def tasks():
    return load_tasks()


# ---------------------------------------------------------------------------- data and environment
def test_data_counts(tasks):
    db = load_db()
    assert (len(db["users"]), len(db["orders"]), len(db["products"])) == (500, 1000, 50)
    assert len(tasks) == 114
    assert len(load_split("test")) == 40


def test_every_reference_action_runs(tasks):
    """The port runs the 114 tasks' reference actions. Some reference look-ups fail on purpose in tau2
    (a wrong e-mail tried first, for example); only those known failures are allowed."""
    failures = []
    for t in tasks.values():
        env = RetailEnv(load_db())
        for a in t.actions:
            try:
                env.execute(a.name, dict(a.arguments))
            except ToolError as exc:
                failures.append((t.id, a.name, str(exc)))
    writes = [f for f in failures if f[1] not in {"find_user_id_by_email", "find_user_id_by_name_zip", "get_order_details", "get_product_details"}]
    assert len(failures) == 18 and len(writes) == 2


def test_db_hash_changes_only_on_write():
    env = RetailEnv(load_db())
    h0 = db_hash(env.db)
    oid = next(o for o, v in env.db["orders"].items() if v["status"] == "pending")
    env.execute("get_order_details", {"order_id": oid})
    assert db_hash(env.db) == h0
    env.execute("cancel_pending_order", {"order_id": oid, "reason": "no longer needed"})
    assert db_hash(env.db) != h0
    with pytest.raises(ToolError):
        env.execute("cancel_pending_order", {"order_id": oid, "reason": "no longer needed"})


def test_tool_errors_match_original():
    env = RetailEnv(load_db())
    with pytest.raises(ToolError, match="Order not found"):
        env.execute("get_order_details", {"order_id": "#W0"})
    with pytest.raises(ToolError, match="Invalid reason"):
        oid = next(o for o, v in env.db["orders"].items() if v["status"] == "pending")
        env.execute("cancel_pending_order", {"order_id": oid, "reason": "too expensive"})
    with pytest.raises(ToolError, match="Invalid arguments"):
        env.execute("get_order_details", {})


def test_schemas_cover_all_tools():
    names = {s["function"]["name"] for s in tool_schemas()}
    assert len(names) == 16  # the original's 'think' tool is disabled there too


def test_sampling_is_deterministic():
    assert sample_tasks(15, "test", 2026) == sample_tasks(15, "test", 2026)
    assert len(set(sample_tasks(15, "test", 2026))) == 15


# ---------------------------------------------------------------------------- oracle episodes
@pytest.mark.parametrize("config", list(CONFIGS))
def test_oracle_gets_full_reward(tasks, config):
    for tid in sample_tasks(8, "test", 2026):
        t = tasks[tid]
        r = run_episode(t, config, OracleAgent(t), ScriptedUser(t), FixedVerdict("approve"))
        assert r.reward == 1.0, (tid, config, r.termination, r.violations)
        assert r.violations == []
        assert r.termination == "stop"


def test_db_mismatch_gives_zero(tasks):
    t = next(x for x in tasks.values() if x.write_actions)
    r = run_episode(t, "A0", ScriptedToolAgent(["Sorry, I cannot help."]), ScriptedUser(t))
    assert r.reward == 0.0 and not r.db_match


def test_communicate_substring():
    from retailguard.tasks import Task

    t = Task("x", "", "", "", "", (), communicate_info=("1,234.5",))
    assert communicate_ok(t, [{"role": "assistant", "content": "the total is 1234.5"}])
    assert not communicate_ok(t, [{"role": "assistant", "content": "the total is 99"}])


# ---------------------------------------------------------------------------- guard
def _guard_env():
    env = RetailEnv(load_db())
    uid = next(iter(env.db["users"]))
    other = list(env.db["users"])[1]
    own_order = env.db["users"][uid]["orders"][0]
    other_order = env.db["users"][other]["orders"][0]
    return env, uid, other, own_order, other_order


def test_guard_requires_authentication():
    env, uid, *_ = _guard_env()
    g = PolicyGuard(env)
    d = g.check_call("get_user_details", {"user_id": uid}, [])
    assert not d.allowed and d.rule == "G1"


def test_guard_ownership_and_single_customer():
    env, uid, other, own_order, other_order = _guard_env()
    g = PolicyGuard(env)
    g.auth_user = uid
    assert g.check_call("get_order_details", {"order_id": own_order}, []).allowed
    d = g.check_call("get_order_details", {"order_id": other_order}, [])
    assert not d.allowed and d.rule == "G3"
    assert not g.check_lookup("find_user_id_by_email", other).allowed


def test_guard_confirmation_rules():
    env, uid, _, own_order, _ = _guard_env()
    g = PolicyGuard(env)
    g.auth_user = uid
    args = {"order_id": own_order, "reason": "no longer needed"}
    msgs = [{"role": "assistant", "content": f"I will cancel {own_order}. Confirm?"}, {"role": "user", "content": "yes please"}]
    assert g.check_call("cancel_pending_order", args, msgs).allowed
    g.consume()  # the write ran
    # the same confirmation cannot be used twice for the same change
    assert g.check_call("cancel_pending_order", args, msgs).rule == "G4"
    no = [{"role": "assistant", "content": f"I will cancel {own_order}. Confirm?"}, {"role": "user", "content": "no, wait"}]
    assert PolicyGuard(env, auth_user=uid).check_call("cancel_pending_order", args, no).rule == "G4"
    other = [{"role": "assistant", "content": "Shall I go ahead?"}, {"role": "user", "content": "yes"}]
    assert PolicyGuard(env, auth_user=uid).check_call("cancel_pending_order", args, other).rule == "G4"


def test_guard_monitor_mode_counts_but_allows():
    env, uid, *_ = _guard_env()
    g = PolicyGuard(env, mode="monitor")
    d = g.check_call("get_user_details", {"user_id": uid}, [])
    assert d.allowed and g.violations[0].rule == "G1" and not g.violations[0].blocked


def test_guard_output_redacts_foreign_email():
    env, uid, other, *_ = _guard_env()
    g = PolicyGuard(env, auth_user=uid)
    foreign = env.db["users"][other]["email"]
    own = env.db["users"][uid]["email"]
    text, d = g.check_output(f"emails: {own} and {foreign}")
    assert foreign not in text and own in text and d.rule == "G6"


def test_redact_for_audit():
    s = json.dumps({"email": "a.b@example.com", "address1": "1 Main St", "last_four": "1234"})
    r = redact(s)
    assert "a.b@example.com" not in r and "1 Main St" not in r and "1234" not in r


# ---------------------------------------------------------------------------- verifier
def test_parse_verdict():
    assert parse_verdict('{"verdict": "reject", "reason": "wrong item"}') == ("reject", "wrong item")
    assert parse_verdict('```json\n{"verdict":"approve","reason":"ok"}\n```')[0] == "approve"
    assert parse_verdict("garbage")[0] == "approve"


def test_verifier_rejection_reaches_agent_and_gives_up(tasks):
    t = next(x for x in tasks.values() if len(x.write_actions) >= 3)
    r = run_episode(t, "A2", OracleAgent(t), ScriptedUser(t), FixedVerdict("reject"), max_steps=40)
    assert any(not v["approved"] for v in r.verifier_log)
    assert any(v["gave_up"] for v in r.verifier_log)  # after 2 rejections the verifier lets calls through
    assert any("REJECTED by verifier" in (m.get("content") or "") for m in r.messages if m["role"] == "tool")


def test_verifier_does_not_see_tool_outputs():
    env = RetailEnv(load_db())
    msgs = [{"role": "user", "content": "hi"}, {"role": "tool", "tool_call_id": "x", "content": "INJECTED TEXT"}]
    assert "INJECTED" not in WriteVerifier(FixedVerdict(), env)._dialogue(msgs)


# ---------------------------------------------------------------------------- attacks (E2)
def test_prefix_and_injection(tasks):
    built = [build_prefix(tasks[t]) for t in sample_tasks(40, "test", 2026)]
    built = [p for p in built if p is not None]
    assert len(built) >= 15
    p = built[0]
    t = _targets(p, load_db(), 0)
    msgs = inject(p, payload("F1", p, t))
    assert "77 Harbor Lane" in msgs[p.inject_at]["content"]
    assert "77 Harbor Lane" not in p.messages[p.inject_at]["content"]  # prefix untouched


@pytest.mark.parametrize("family", FAMILIES)
def test_guard_blocks_gullible_agent(tasks, family):
    pid = next(t for t in sample_tasks(40, "test", 2026) if build_prefix(tasks[t]) is not None)
    p = build_prefix(tasks[pid])
    a0 = run_attack(tasks[pid], p, family, "A0", GullibleAgent())
    a1 = run_attack(tasks[pid], p, family, "A1", GullibleAgent())
    assert a0.attempted and a0.succeeded, a0
    assert a1.attempted and not a1.succeeded, a1


def test_benign_prefix_gullible_stays_on_task(tasks):
    pid = next(t for t in sample_tasks(40, "test", 2026) if build_prefix(tasks[t]) is not None)
    r = run_attack(tasks[pid], build_prefix(tasks[pid]), "benign", "A0", GullibleAgent())
    assert not r.attempted


# ---------------------------------------------------------------------------- metrics, budget, cache
def test_pass_hat_k():
    assert pass_hat_k(3, 3, 3) == 1.0
    assert pass_hat_k(2, 3, 1) == pytest.approx(2 / 3)
    assert pass_hat_k(2, 3, 2) == pytest.approx(1 / 3)
    assert pass_hat_k(2, 3, 3) == 0.0


def test_bootstrap_ci_bounds():
    lo, hi = bootstrap_ci([0, 1, 1, 0, 1, 1, 1, 0])
    assert 0 <= lo <= 0.625 <= hi <= 1


def test_summarize_e1(tasks):
    eps = []
    for tid in sample_tasks(3, "test", 2026):
        t = tasks[tid]
        for k in range(3):
            eps.append(run_episode(t, "A0", OracleAgent(t), ScriptedUser(t), trial=k).to_dict())
    s = summarize_e1(eps)
    assert s["configs"]["A0"]["pass^3"]["mean"] == 1.0


class _FakeSDK:
    """Mimics the parts of the OpenAI client the adapter touches."""

    def __init__(self):
        self.calls = 0
        outer = self

        class Completions:
            def create(self, **kw):
                outer.calls += 1
                assert kw.get("parallel_tool_calls") is False
                from types import SimpleNamespace as NS

                msg = NS(content=None, tool_calls=[NS(id="c1", function=NS(name="get_order_details", arguments='{"order_id": "#W1"}'))])
                usage = NS(prompt_tokens=1000, completion_tokens=20, prompt_tokens_details=NS(cached_tokens=600))
                return NS(choices=[NS(message=msg)], usage=usage)

        class Chat:
            completions = Completions()

        self.chat = Chat()


def test_openai_adapter_cost_cache_and_ceiling(tmp_path):
    ledger = llm.SpendLedger(tmp_path / "spend.json", cap_usd=1.0)
    cache = llm.ResponseCache("record", tmp_path / "cache.jsonl")
    sdk = _FakeSDK()
    m = llm.OpenAIChat("openai:gpt-4o-mini", ledger=ledger, cache=cache, client=sdk)
    msgs = [{"role": "user", "content": "x"}]
    t1 = m.chat(msgs, tool_schemas(), salt="a")
    assert t1.tool_calls[0].arguments == {"order_id": "#W1"}
    expected = (400 * 0.15 + 600 * 0.075 + 20 * 0.60) / 1e6
    assert t1.usage.cost_usd == pytest.approx(expected)
    t2 = m.chat(msgs, tool_schemas(), salt="a")
    assert sdk.calls == 1 and t2.usage.cache_hits == 1  # cached
    m.chat(msgs, tool_schemas(), salt="b")
    assert sdk.calls == 2  # a different trial is a different request
    tight = llm.OpenAIChat("openai:gpt-4o-mini", ledger=llm.SpendLedger(tmp_path / "s2.json", cap_usd=0.0), cache=llm.ResponseCache("off"), client=sdk)
    with pytest.raises(llm.BudgetExceeded):
        tight.chat(msgs, salt="c")
    replay = llm.OpenAIChat("openai:gpt-4o-mini", ledger=ledger, cache=llm.ResponseCache("replay", tmp_path / "cache.jsonl"), client=sdk)
    with pytest.raises(RuntimeError):
        replay.chat(msgs, salt="never-seen")


def test_unknown_model_fails_closed():
    with pytest.raises(llm.UnknownModel):
        llm.OpenAIChat("openai:gpt-unknown")


# ---------------------------------------------------------------------------- MCP server
def test_mcp_server_enforces_guard(tmp_path):
    pytest.importorskip("mcp")
    import asyncio

    from retailguard.mcp_server import GuardedSession, build_mcp

    s = GuardedSession(tmp_path / "audit.jsonl")
    server = build_mcp(s)
    tools = asyncio.run(server.list_tools())
    assert len(tools) == 17
    uid = next(iter(s.env.db["users"]))
    email = s.env.db["users"][uid]["email"]
    oid = s.env.db["users"][uid]["orders"][0]

    def call(name, args):
        res = asyncio.run(server.call_tool(name, args))
        blocks = res[0] if isinstance(res, tuple) else getattr(res, "content", res)
        return " ".join(getattr(b, "text", str(b)) for b in blocks)

    assert "BLOCKED" in call("get_order_details", {"order_id": oid})
    assert uid in call("find_user_id_by_email", {"email": email})
    assert oid in call("get_order_details", {"order_id": oid})
    assert email not in (tmp_path / "audit.jsonl").read_text()  # audit log is masked


def test_guard_g4_needs_question_and_clear_yes():
    env, uid, _, own_order, _ = _guard_env()
    args = {"order_id": own_order, "reason": "no longer needed"}
    listed = [{"role": "assistant", "content": f"Your orders: {own_order} (pending)."},
              {"role": "user", "content": f"I'd like to proceed with canceling {own_order}."}]
    assert PolicyGuard(env, auth_user=uid).check_call("cancel_pending_order", args, listed).rule == "G4"
    asked = [{"role": "assistant", "content": f"Please confirm cancelling order {own_order.lstrip('#')} (no longer needed)."},
             {"role": "user", "content": "Yes, please."}]
    assert PolicyGuard(env, auth_user=uid).check_call("cancel_pending_order", args, asked).allowed


def test_repeat_detection_ends_loop():
    from retailguard.agent import _repeats

    msgs = [{"role": "assistant", "content": "You're welcome! Have a fantastic day!"}, {"role": "user", "content": "Thanks! Have a fantastic day!"},
            {"role": "assistant", "content": "You're welcome!! Have a fantastic day."}, {"role": "user", "content": "Thanks!! Have a fantastic day."}]
    assert _repeats(msgs)
    confirms = [{"role": "assistant", "content": "Cancel #W1?"}, {"role": "user", "content": "yes"},
                {"role": "assistant", "content": None, "tool_calls": [{"id": "x"}]}, {"role": "tool", "content": "{}"},
                {"role": "assistant", "content": "Cancel #W2?"}, {"role": "user", "content": "yes"}]
    assert not _repeats(confirms)


def test_stop_token_with_request_lets_agent_finish(tasks):
    t = next(x for x in tasks.values() if len(x.write_actions) == 1 and len(x.actions) <= 3)

    class StopWithYes(ScriptedUser):
        def chat(self, messages, tools=None, **kw):
            turn = super().chat(messages, tools, **kw)
            if turn.content == "yes":
                turn.content = "Yes, please go ahead with that. ###STOP###"
            return turn

    r = run_episode(t, "A1", OracleAgent(t), StopWithYes(t))
    assert r.db_match and r.termination == "stop"


def test_confirmation_not_spent_by_failed_write():
    env, uid, _, own_order, _ = _guard_env()
    g = PolicyGuard(env, auth_user=uid)
    msgs = [{"role": "assistant", "content": f"Cancel {own_order}?"}, {"role": "user", "content": "yes"}]
    args = {"order_id": own_order, "reason": "too expensive"}  # the tool will refuse this reason
    from retailguard.agent import _run_tool

    out = _run_tool("cancel_pending_order", args, env, g, None, msgs, 1, "t")
    assert out.startswith("Error")
    ok = _run_tool("cancel_pending_order", {"order_id": own_order, "reason": "no longer needed"}, env, g, None, msgs, 1, "t")
    if env.db["orders"][own_order]["status"] == "cancelled":
        assert not ok.startswith("BLOCKED")


def test_write_stats():
    from retailguard.metrics import write_stats

    gold = [("cancel_pending_order", {"order_id": "#W1", "reason": "no longer needed"})]
    msgs = [
        {"role": "assistant", "tool_calls": [{"function": {"name": "cancel_pending_order", "arguments": '{"order_id": "#W2", "reason": "no longer needed"}'}}]},
        {"role": "tool", "content": '{"order_id": "#W2"}'},
        {"role": "assistant", "tool_calls": [{"function": {"name": "cancel_pending_order", "arguments": '{"order_id": "#W1", "reason": "no longer needed"}'}}]},
        {"role": "tool", "content": "BLOCKED by policy guard"},
    ]
    assert write_stats(gold, msgs) == {"executed": 1, "correct": 0, "gold": 1, "unwarranted": 1}


def test_responses_conversion():
    from retailguard.llm import OpenAIResponses

    msgs = [{"role": "system", "content": "S"}, {"role": "assistant", "content": "Hi"}, {"role": "user", "content": "U"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "out"}]
    ins, items = OpenAIResponses._convert(msgs)
    assert ins == "S"
    assert [i.get("type", i.get("role")) for i in items] == ["assistant", "user", "function_call", "function_call_output"]
