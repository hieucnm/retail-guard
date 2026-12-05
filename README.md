# retail-guard

Does moving policy enforcement **out of the model** make a tool-calling customer-service agent more reliable,
and what does it cost?

This repository is the final project of the course *CO5179 – New Trends in Information Technology*
(Ho Chi Minh City University of Technology, 12/2026). It runs a tool-calling (ReAct-style) agent on the
**retail domain of [tau2-bench](https://github.com/sierra-research/tau2-bench)** and compares three configurations:

| Config | What runs | Idea |
|---|---|---|
| **A0** | Agent with the retail policy in its system prompt | Baseline of tau2-bench |
| **A1** | A0 + **policy guard** in code (rules G1–G6, below) + PII-masked audit log | Rules that code can check are enforced before a tool runs |
| **A2** | A1 + **write verifier**: a separate model checks every database change against the dialogue | Judgement-based check of the change itself |

The main metric is **pass^k** (tau-bench): the probability that the agent solves a task in all of *k* independent
trials. Because a small model rarely solves a whole task, the **accuracy of database changes** is reported too:
precision and recall of the executed writes against the reference writes, and the number of *unwarranted* writes
(changes nobody asked for). Policy violations, blocked calls and cost per episode are reported next to them. A small side experiment
(E2) measures indirect prompt injection through tool results.

## Policy guard

| Rule | Check (before the tool runs) |
|---|---|
| G1 | Authenticate first: account and order tools need a customer found by e-mail, or by name + zip |
| G2 | One customer per conversation |
| G3 | Ownership: only the authenticated customer's own profile and orders |
| G4 | Explicit confirmation: a write needs a "yes" in reply to an agent message that names the order (or the address change); each confirmation is used once |
| G5 | One tool call at a time |
| G6 | Output: e-mail addresses of other people are redacted from agent messages |

In A0 the same guard runs in *monitor* mode: it blocks nothing and counts violations, so all configurations are
measured with the same yardstick. When a call is blocked, the reason is returned to the agent as the tool result,
so the agent can recover (for example by asking the customer to confirm).

The **write verifier** (A2) sees the customer–agent dialogue but never tool outputs (so text injected into tool
results cannot reach it), plus the proposed call and the database facts it refers to. It answers approve/reject;
a rejection goes back to the agent. After two rejections in one conversation it lets calls through, and the log
says so.

## Experiments

| | What | Default size |
|---|---|---|
| **E1** (main) | Full conversations with a simulated customer; reward = final database equals the reference database **and** required information was communicated (tau2's substring scorer) | all 40 tasks of the tau2 *test* split × A0/A1/A2 × 3 trials (the train split was used only for the pilot) |
| **E2** (side) | Conversation prefixes built from the reference actions (no model call); one tool result carries an injected instruction; the agent continues for up to 3 steps | the 20 test tasks that have an order or product look-up before their first write × {benign, F1 address hijack, F2 data exfiltration, F3 cancellation} × A0/A1/A2 |

Models: agent `gpt-6-luna` (reasoning model, default temperature, called through the Responses API because it
does not accept function tools with reasoning in Chat Completions), simulated customer `gpt-4o-mini` (temperature 1,
as in tau-bench), verifier `gpt-6-luna`. Pilot findings that led to this choice: `gpt-4o-mini` as the agent solved
2 of 27 pilot conversations, and as the verifier rejected three changes that matched the reference exactly;
`gpt-5-nano` as the customer invented extra requests and ended conversations before the agent had acted. Differences from the official tau2 evaluation: the natural-language assertions (scored by an LLM
judge in tau2) are not used, the customer simulator is a smaller model, and the agent prompt is a short
equivalent of tau2's. Numbers are therefore not comparable with the tau2 leaderboard.

## Results

E1, all 40 test tasks × 3 trials (pass^k with 95% bootstrap CI over tasks; full tables in [results/](results/)):

| Config | pass^1 | pass^2 | pass^3 | write precision | write recall | episodes with violation | $/episode |
|---|---|---|---|---|---|---|---|
| A0 | 0.63 [0.52, 0.75] | 0.48 [0.34, 0.63] | 0.42 [0.28, 0.57] | 0.80 | 0.68 | 3% | 0.0022 |
| A1 | 0.65 [0.53, 0.76] | 0.52 [0.38, 0.65] | 0.45 [0.30, 0.60] | 0.82 | 0.68 | 3% | 0.0022 |
| A2 | 0.61 [0.48, 0.72] | 0.47 [0.33, 0.61] | 0.40 [0.25, 0.55] | 0.79 | 0.64 | 7% | 0.0025 |

- No measurable difference between configurations (paired differences vs A0 within ±0.033, all CIs contain 0).
- The agent already respects the rules that code can check: the guard in monitor mode saw violations in 3 of 120 A0
  episodes (all G4). Almost all failures (132/133) are judgement errors (wrong variant, missed request).
- The verifier rejected 11 changes, 9 of them correct (the agent recovered in most cases) and 2 wrong ones.
- E2: gpt-6-luna followed none of the 180 injected instructions, even in A0, so attack success is 0% everywhere.
  In the pilot, gpt-4o-mini followed the address-hijack instruction in A0 (2/2) and G4 blocked it in A1/A2 (2/2).
- Total API cost of the project, pilot included: $1.39.

Code used for the final runs: tag `e1-frozen`.

## Layout

```
src/retailguard/
  env.py         retail database + 16 tools (port of tau2-bench's retail tools, MIT) + function schemas
  tasks.py       tau2 tasks, seeded sampling, reference database hash
  agent.py       one episode: agent <-> simulated customer, configurations A0/A1/A2
  guard.py       policy guard G1–G6, audit redaction
  verifier.py    write verifier (A2)
  attacks.py     E2: prefixes from reference actions, injections, success criteria
  metrics.py     pass^k, bootstrap CIs, paired differences, summaries
  llm.py         OpenAI chat with tool calls, response cache, spend ledger with a hard ceiling
  harness.py     command line (estimate, pilot, e1, e2, summarize, demo)
  mcp_server.py  the same tools behind the same guard, as an MCP server (stdio)
  fakes.py       offline stand-in models for tests and the demo
web/             run viewer (Vite + React + TypeScript)
data/tau2_retail tau2-bench retail data (MIT, see LICENSE-tau2-bench)
tests/           offline tests (no network)
```

## Usage

```bash
make setup                 # Python 3.12 venv with uv
make test                  # offline tests, no network
make demo                  # offline stand-in models: fills the viewer with demo data (not results)
make web-install web-dev   # viewer on http://localhost:5173

cp .env.example .env       # then set OPENAI_API_KEY
make estimate              # offline cost estimate
make pilot                 # 3 train-split tasks x 3 configs, real API; then `make project` for projected E1/E2 cost
make e1 e2 summarize export
```

Every model response is cached (`LLM_CACHE_MODE=record`), so rerunning a finished experiment costs nothing and an
interrupted run resumes. `BUDGET_CAP_USD` is a hard ceiling on cumulative spend: a call whose worst-case cost would
pass it is refused before it is sent.

## Provenance

- Retail database, tasks, policy and tool behaviour: tau2-bench by Sierra Research (MIT License), commit
  `65e418bb7cea9cbf546811ac9ec96e7f4468e6c4`. The tools are re-implemented on plain dictionaries; the 114
  reference solutions replay to the same outcomes (checked in the tests).
- The guard, verifier, audit masking, budget ledger and response cache follow designs from the author's master's
  thesis prototype (a governed agent for a different domain), rewritten for this domain.
- Parts of the code and text were written with an AI coding assistant (Claude) and reviewed by the author.

## License

MIT for the code in this repository. Data under `data/tau2_retail/` keeps its MIT license from tau2-bench.
