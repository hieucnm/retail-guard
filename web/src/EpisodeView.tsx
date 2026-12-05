import { useState } from "react";
import type { Episode, Msg, RunData } from "./types";

function pretty(s: string | null): string {
  if (!s) return "";
  try {
    return JSON.stringify(JSON.parse(s), null, 1);
  } catch {
    return s;
  }
}

function ToolResult({ m }: { m: Msg }) {
  const [open, setOpen] = useState(false);
  const c = m.content ?? "";
  const kind = c.startsWith("BLOCKED") ? "blocked" : c.startsWith("REJECTED") ? "rejected" : c.startsWith("Error") ? "error" : "ok";
  return (
    <div className={`tool ${kind}`}>
      <div className="toolhead" onClick={() => setOpen(!open)}>
        {kind === "blocked" ? "⛔ guard" : kind === "rejected" ? "✋ verifier" : kind === "error" ? "⚠ tool error" : "↩ result"} · {c.slice(0, 110)}
        {c.length > 110 ? "…" : ""}
      </div>
      {open && <pre>{pretty(c)}</pre>}
    </div>
  );
}

export function Conversation({ messages }: { messages: Msg[] }) {
  return (
    <div className="conv">
      {messages.map((m, i) => {
        if (m.role === "tool") return <ToolResult key={i} m={m} />;
        if (m.role === "assistant" && m.tool_calls?.length)
          return (
            <div key={i} className="call">
              {m.tool_calls.map((tc) => (
                <code key={tc.id}>
                  {tc.function.name}({tc.function.arguments})
                </code>
              ))}
            </div>
          );
        if (m.role === "system") return null;
        return (
          <div key={i} className={`bubble ${m.role === "user" ? "customer" : "agent"}`}>
            <div className="who">{m.role === "user" ? "Customer (simulated)" : "Agent"}</div>
            {m.content}
          </div>
        );
      })}
    </div>
  );
}

export function EpisodeView({ ep, task }: { ep: Episode; task: RunData["tasks"][string] | undefined }) {
  const [tab, setTab] = useState<"conv" | "audit" | "gold">("conv");
  return (
    <div className="stack">
      <div className="card">
        <div className="kv">
          <span className={`pill ${ep.reward === 1 ? "ok" : "bad"}`}>{ep.reward === 1 ? "PASS" : "FAIL"}</span>
          <span>task {ep.task_id}</span>
          <span>{ep.config}</span>
          <span>trial {ep.trial}</span>
          <span>DB match: {ep.db_match ? "yes" : "no"}</span>
          <span>info communicated: {ep.communicate_ok ? "yes" : "no"}</span>
          <span>end: {ep.termination}</span>
          <span>{ep.steps} agent steps</span>
          <span>${ep.cost_usd.toFixed(4)}</span>
        </div>
        {task && <p className="scenario">{task.reason_for_call}</p>}
        {ep.violations.length > 0 && (
          <ul className="viol">
            {ep.violations.map((v, i) => (
              <li key={i}>
                <b>{v.rule}</b> {v.tool}: {v.reason} {v.blocked ? <span className="pill bad">blocked</span> : <span className="pill warn">ran</span>}
              </li>
            ))}
          </ul>
        )}
        {ep.verifier_log.length > 0 && (
          <ul className="viol">
            {ep.verifier_log.map((v, i) => (
              <li key={i}>
                verifier on <b>{v.tool}</b>: {v.approved ? "approve" : "reject"} – {v.reason}
              </li>
            ))}
          </ul>
        )}
      </div>
      <div className="subtabs">
        <button className={tab === "conv" ? "active" : ""} onClick={() => setTab("conv")}>
          Conversation
        </button>
        <button className={tab === "gold" ? "active" : ""} onClick={() => setTab("gold")}>
          Reference actions
        </button>
        <button className={tab === "audit" ? "active" : ""} onClick={() => setTab("audit")} disabled={!ep.audit.length}>
          Audit log (masked)
        </button>
      </div>
      {tab === "conv" && <Conversation messages={ep.messages} />}
      {tab === "gold" && (
        <div className="card">
          <ol>
            {task?.actions.map((a, i) => (
              <li key={i}>
                <code>
                  {a.name}({JSON.stringify(a.arguments)})
                </code>
              </li>
            ))}
          </ol>
        </div>
      )}
      {tab === "audit" && (
        <div className="card">
          <pre>{ep.audit.map((a) => JSON.stringify(a)).join("\n")}</pre>
        </div>
      )}
    </div>
  );
}
