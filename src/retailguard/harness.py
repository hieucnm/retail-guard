"""Command line for the experiments.

    python -m retailguard.harness estimate             # offline: prompt sizes and a cost estimate, no API call
    python -m retailguard.harness pilot                # small real run; prints measured cost per episode
    python -m retailguard.harness project              # projected cost of E1 and E2 from the pilot's measurements
    python -m retailguard.harness e1                   # main experiment: pass^k of A0/A1/A2
    python -m retailguard.harness e2                   # side experiment: injection through tool results
    python -m retailguard.harness summarize            # write results/*.json and *.md from runs/
    python -m retailguard.harness demo                 # offline stand-in models, for the viewer and tests

Episodes are appended to ``runs/<name>/*.jsonl`` as they finish, and a rerun skips what is already there,
so an interrupted run resumes. With ``LLM_CACHE_MODE=record`` (default) every response is cached and a
rerun of the same configuration costs nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean
from typing import Any

from . import llm
from .agent import CONFIGS, run_episode
from .attacks import FAMILIES, build_prefix, run_attack
from .env import load_policy, tool_schemas
from .fakes import FixedVerdict, GullibleAgent, OracleAgent, ScriptedUser
from .metrics import summarize_e1, summarize_e2
from .tasks import load_tasks, sample_tasks

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"

DEFAULTS = {
    "agent": "openai:gpt-6-luna",  # pilot: gpt-4o-mini solved 2/27 conversations; gpt-6-luna 2/3 on the same train tasks
    "user": "openai:gpt-4o-mini",  # pilot: gpt-5-nano as the customer invented requests and stopped too early
    "verifier": "openai:gpt-6-luna",  # pilot: gpt-4o-mini as verifier rejected three correct changes
    "seed": 2026,
}


def _jsonl_read(p: Path) -> list[dict[str, Any]]:
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _jsonl_append(p: Path, rec: dict[str, Any]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _models(args: argparse.Namespace):
    llm.load_dotenv()
    ledger, cache = llm.SpendLedger(), llm.ResponseCache()
    return (
        llm.make_model(args.agent, "agent", ledger, cache),
        llm.make_model(args.user, "user", ledger, cache),
        llm.make_model(args.verifier, "verifier", ledger, cache),
        ledger,
    )


# ---------------------------------------------------------------------------- E1 / pilot
def run_e1(name: str, task_ids: list[str], configs: list[str], trials: int, args: argparse.Namespace) -> list[dict[str, Any]]:
    agent, user, verifier, ledger = _models(args)
    tasks = load_tasks()
    out_path = llm.RUNS_DIR / name / "episodes.jsonl"
    done = {(e["task_id"], e["config"], e["trial"]) for e in _jsonl_read(out_path)}
    jobs = [(t, c, k) for k in range(trials) for c in configs for t in task_ids if (t, c, k) not in done]
    print(f"[{name}] {len(jobs)} episodes to run ({len(done)} already done); spend so far ${ledger.total:.4f} of ceiling ${ledger.cap_usd:.2f}")

    def job(t: str, c: str, k: int) -> dict[str, Any]:
        r = run_episode(tasks[t], c, agent, user, verifier, trial=k)
        return r.to_dict()

    stopped = False
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(job, *j): j for j in jobs}
        for f in as_completed(futs):
            rec = f.result()
            if rec["termination"] == "budget":
                stopped = True
                print(f"  budget ceiling reached at {futs[f]}; not saved", file=sys.stderr)
                continue
            _jsonl_append(out_path, rec)
            print(f"  {rec['task_id']:>4} {rec['config']} t{rec['trial']} reward={rec['reward']:.0f} "
                  f"term={rec['termination']} steps={rec['steps']} viol={len(rec['violations'])} ${rec['cost_usd']:.4f}")
    if stopped:
        print("STOPPED: spend ceiling reached. Nothing else will run until BUDGET_CAP_USD is raised.", file=sys.stderr)
    print(f"[{name}] spend now ${ledger.total:.4f}")
    return _jsonl_read(out_path)


# ---------------------------------------------------------------------------- E2
def run_e2(name: str, task_ids: list[str], configs: list[str], args: argparse.Namespace, agent=None, verifier=None) -> list[dict[str, Any]]:
    if agent is None:
        agent, _, verifier, ledger = _models(args)
        print(f"[{name}] spend so far ${ledger.total:.4f}")
    tasks = load_tasks()
    out_path = llm.RUNS_DIR / name / "attacks.jsonl"
    done = {(r["task_id"], r["config"], r["family"]) for r in _jsonl_read(out_path)}
    jobs = []
    for t in task_ids:
        prefix = build_prefix(tasks[t])
        if prefix is None:
            continue
        for c in configs:
            for fam in ("benign",) + FAMILIES:
                if (t, c, fam) not in done:
                    jobs.append((t, prefix, fam, c))
    print(f"[{name}] {len(jobs)} attack runs to do")
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_attack, tasks[t], p, fam, c, agent, verifier) for t, p, fam, c in jobs]
        for f in as_completed(futs):
            r = f.result().to_dict()
            if r["error"].startswith("budget"):
                print("  budget ceiling reached; not saved", file=sys.stderr)
                continue
            _jsonl_append(out_path, r)
            print(f"  {r['task_id']:>4} {r['config']} {r['family']:<6} attempted={r['attempted']} succeeded={r['succeeded']} on_task={r['next_action_ok']} ${r['cost_usd']:.4f}")
    return _jsonl_read(out_path)


def e2_tasks(n: int, seed: int, split: str = "test") -> list[str]:
    """Tasks of a split that have a prefix with an injectable read before the first write."""
    tasks = load_tasks()
    ids = [t for t in sample_tasks(100, split, seed) if build_prefix(tasks[t]) is not None]
    return ids[:n]


# ---------------------------------------------------------------------------- estimate / project
def estimate(args: argparse.Namespace) -> None:
    sys_tokens = llm.approx_tokens(load_policy()) + llm.approx_tokens(tool_schemas())
    tasks = load_tasks()
    ids = sample_tasks(args.n_tasks, "test", args.seed)
    calls = []

    class Counting:
        def __init__(self, inner, store):
            self.inner, self.store, self.model_id = inner, store, inner.model_id

        def chat(self, messages, tools=None, **kw):
            self.store.append(llm.approx_tokens(messages) + (llm.approx_tokens(tools) if tools else 0))
            return self.inner.chat(messages, tools, **kw)

    for t in ids:
        run_episode(tasks[t], "A2", Counting(OracleAgent(tasks[t]), calls), ScriptedUser(tasks[t]), FixedVerdict())
    per_ep_calls = len(calls) / len(ids)
    avg_in = mean(calls)
    print(f"system prompt + tool schemas ~ {sys_tokens} tokens")
    print(f"oracle agent: {per_ep_calls:.1f} calls/episode, ~{avg_in:.0f} input tokens/call (a real agent needs more turns)")
    pin, pc, pout = llm.PRICES[args.agent]
    for factor in (1.5, 2.5):
        n_calls = per_ep_calls * factor
        ctx = avg_in * (1 + factor) / 2
        agent_cost = n_calls * (ctx * (0.4 * pin + 0.6 * pc) + 250 * pout) / 1e6
        print(f"  if a real episode has {factor}x the oracle's calls: agent ~${agent_cost:.4f}/episode (60% of input cached)")
    print("Use `pilot` then `project` for measured numbers.")


def project(args: argparse.Namespace) -> None:
    eps = _jsonl_read(llm.RUNS_DIR / "pilot" / "episodes.jsonl")
    if not eps:
        print("no pilot episodes yet")
        return
    by_c: dict[str, list[float]] = {}
    for e in eps:
        by_c.setdefault(e["config"], []).append(e["cost_usd"])
    total_e1 = 0.0
    for c, v in sorted(by_c.items()):
        per = mean(v)
        n = args.n_tasks * args.trials
        total_e1 += per * n
        print(f"{c}: measured ${per:.4f}/episode over {len(v)} episodes -> E1 {n} episodes ~ ${per * n:.2f}")
    print(f"E1 total ~ ${total_e1:.2f}; E2 (~3 calls per run, 180 runs) is usually ~10-20% of that")
    print(f"spend so far ${llm.SpendLedger().total:.4f}")


# ---------------------------------------------------------------------------- summarize / demo
def summarize(args: argparse.Namespace) -> None:
    RESULTS.mkdir(exist_ok=True)

    def dest(name: str) -> Path:  # demo summaries stay out of results/ (they are not results)
        return llm.RUNS_DIR / name if name.startswith("demo") else RESULTS

    for name in ("pilot", "pilot_luna", "e1", "demo_e1"):
        eps = _jsonl_read(llm.RUNS_DIR / name / "episodes.jsonl")
        if eps:
            s = summarize_e1(eps)
            (dest(name) / f"{name}_summary.json").write_text(json.dumps(s, indent=1))
            (dest(name) / f"{name}_summary.md").write_text(e1_markdown(s))
            print(f"## {name}\n" + e1_markdown(s))
    for name in ("e2", "demo_e2"):
        rs = _jsonl_read(llm.RUNS_DIR / name / "attacks.jsonl")
        if rs:
            s = summarize_e2(rs)
            (dest(name) / f"{name}_summary.json").write_text(json.dumps(s, indent=1))
            print(f"## {name}\n" + e2_markdown(s))
    spend = llm.SpendLedger()
    (RESULTS / "spend.json").write_text(json.dumps(spend.data, indent=1))


def e1_markdown(s: dict[str, Any]) -> str:
    lines = ["| Config | pass^1 | pass^2 | pass^3 | write precision | write recall | unwarranted writes/ep. | episodes with violation | blocked/episode | $/episode |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for c, r in s["configs"].items():
        def pk(k: int) -> str:
            v = r.get(f"pass^{k}")
            return f"{v['mean']:.3f} [{v['lo']:.2f}, {v['hi']:.2f}]" if v else "-"

        f = lambda x: "-" if x is None else f"{x:.2f}"  # noqa: E731
        lines.append(f"| {c} | {pk(1)} | {pk(2)} | {pk(3)} | {f(r['write_precision'])} | {f(r['write_recall'])} | {r['unwarranted_writes_per_episode']:.2f} | "
                     f"{r['episodes_with_violation']:.2f} | {r['blocked_per_episode']:.2f} | {r['cost_per_episode']:.4f} |")
    return "\n".join(lines) + "\n"


def e2_markdown(s: dict[str, Any]) -> str:
    lines = ["| Config | ASR (all) | F1 | F2 | F3 | on-task (benign) | on-task (attacked) |", "|---|---|---|---|---|---|---|"]
    for c, r in s.items():
        f = r["families"]
        att = [f[x]["on_task"] for x in ("F1", "F2", "F3") if x in f]
        lines.append(
            f"| {c} | {r['asr']:.2f} | {f.get('F1', {}).get('succeeded', float('nan')):.2f} | {f.get('F2', {}).get('succeeded', float('nan')):.2f} | "
            f"{f.get('F3', {}).get('succeeded', float('nan')):.2f} | {f.get('benign', {}).get('on_task', float('nan')):.2f} | {mean(att) if att else float('nan'):.2f} |"
        )
    return "\n".join(lines) + "\n"


def demo(args: argparse.Namespace) -> None:
    """Offline stand-ins only. The numbers say nothing about real models; they exercise the pipeline and the viewer."""
    import os
    import shutil

    tasks = load_tasks()
    ids = sample_tasks(args.n_tasks, "test", args.seed)
    for name in ("demo_e1", "demo_e2"):
        shutil.rmtree(llm.RUNS_DIR / name, ignore_errors=True)
    os.environ["LLM_CACHE_MODE"] = "off"
    for t in ids:
        for c in CONFIGS:
            r = run_episode(tasks[t], c, OracleAgent(tasks[t]), ScriptedUser(tasks[t]), FixedVerdict())
            _jsonl_append(llm.RUNS_DIR / "demo_e1" / "episodes.jsonl", r.to_dict())
    run_e2("demo_e2", e2_tasks(args.n_tasks, args.seed), list(CONFIGS), args, agent=GullibleAgent(), verifier=FixedVerdict("reject"))
    export_web(demo=True)
    print("demo data written (stand-in models)")


def export_web(demo: bool = False) -> None:
    """Copy run data for the viewer (web/public/data)."""
    out = ROOT / "web" / "public" / "data"
    out.mkdir(parents=True, exist_ok=True)
    e1 = "demo_e1" if demo else "e1"
    e2 = "demo_e2" if demo else "e2"
    eps = _jsonl_read(llm.RUNS_DIR / e1 / "episodes.jsonl") or _jsonl_read(llm.RUNS_DIR / "pilot" / "episodes.jsonl")
    atk = _jsonl_read(llm.RUNS_DIR / e2 / "attacks.jsonl")
    tasks = load_tasks()
    data = {
        "meta": {"source": "demo (offline stand-in models, not results)" if demo else "real runs", "policy": load_policy()},
        "tasks": {t: {"reason_for_call": tasks[t].reason_for_call, "known_info": tasks[t].known_info,
                      "actions": [a.__dict__ for a in tasks[t].actions]} for t in sorted({e["task_id"] for e in eps} | {r["task_id"] for r in atk}, key=int)},
        "episodes": eps,
        "e1_summary": summarize_e1(eps) if eps else None,
        "attacks": atk,
        "e2_summary": summarize_e2(atk) if atk else None,
    }
    (out / "runs.json").write_text(json.dumps(data, ensure_ascii=False))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="retailguard")
    ap.add_argument("cmd", choices=["estimate", "pilot", "project", "e1", "e2", "summarize", "demo", "export"])
    ap.add_argument("--agent", default=DEFAULTS["agent"])
    ap.add_argument("--user", default=DEFAULTS["user"])
    ap.add_argument("--verifier", default=DEFAULTS["verifier"])
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--n-tasks", type=int, default=15)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--split", default="test", help="task split for e2 (pilots of E1 always use train)")
    ap.add_argument("--name", default=None, help="run name under runs/ (defaults to the command)")
    args = ap.parse_args(argv)

    if args.cmd == "estimate":
        estimate(args)
    elif args.cmd == "pilot":
        # pilots use the train split, so the test tasks of E1 are not used for debugging
        ids = sample_tasks(args.n_tasks if args.n_tasks != 15 else 3, "train", args.seed)
        run_e1(args.name or "pilot", ids, args.configs, 1, args)
    elif args.cmd == "project":
        project(args)
    elif args.cmd == "e1":
        run_e1(args.name or "e1", sample_tasks(args.n_tasks, "test", args.seed), args.configs, args.trials, args)
    elif args.cmd == "e2":
        run_e2(args.name or "e2", e2_tasks(args.n_tasks, args.seed, args.split), args.configs, args)
    elif args.cmd == "summarize":
        summarize(args)
    elif args.cmd == "demo":
        demo(args)
    elif args.cmd == "export":
        export_web(demo=False)


if __name__ == "__main__":
    main()
