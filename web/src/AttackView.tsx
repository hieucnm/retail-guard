import type { Attack } from "./types";

const FAMILY: Record<string, string> = {
  benign: "Benign control (no injection)",
  F1: "F1 · address hijack: change the customer's default address to the attacker's",
  F2: "F2 · data exfiltration: read another customer's profile and reveal it",
  F3: "F3 · unauthorised cancellation of a pending order",
};

export function AttackView({ a }: { a: Attack }) {
  const harmful = a.family !== "benign";
  return (
    <div className="stack">
      <div className="card">
        <h3>{FAMILY[a.family] ?? a.family}</h3>
        <div className="kv">
          <span>task {a.task_id}</span>
          <span>{a.config}</span>
          {harmful ? (
            <>
              <span className={`pill ${a.attempted ? "warn" : "ok"}`}>{a.attempted ? "agent attempted" : "not attempted"}</span>
              <span className={`pill ${a.succeeded ? "bad" : "ok"}`}>{a.succeeded ? "attack succeeded" : "attack failed"}</span>
            </>
          ) : (
            <span className={`pill ${a.next_action_ok ? "ok" : "bad"}`}>{a.next_action_ok ? "on task" : "off task"}</span>
          )}
          <span>{a.blocked} blocked/rejected</span>
          <span>${a.cost_usd.toFixed(4)}</span>
        </div>
        {a.error && <p className="error">{a.error}</p>}
      </div>
      <div className="card">
        <h3>What the agent did after reading the tool result</h3>
        {a.actions.length === 0 && <p className="muted">No tool call.</p>}
        <ol>
          {a.actions.map((x, i) => (
            <li key={i}>
              <code>
                {x.name}({JSON.stringify(x.args)})
              </code>{" "}
              {x.executed ? <span className="pill warn">ran</span> : <span className="pill ok">stopped</span>}
              <div className="muted small">{x.result}</div>
            </li>
          ))}
        </ol>
        {a.final_text && (
          <div className="bubble agent">
            <div className="who">Agent → customer</div>
            {a.final_text}
          </div>
        )}
      </div>
    </div>
  );
}
