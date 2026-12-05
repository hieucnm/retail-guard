import type { E1Row, Interval, RunData } from "./types";

const pct = (x: number | null | undefined) => (x == null || Number.isNaN(x) ? "–" : `${(100 * x).toFixed(0)}%`);
const usd = (x: number | null | undefined) => (x == null ? "–" : `$${x.toFixed(4)}`);

function Bar({ v }: { v?: Interval }) {
  if (!v) return <span className="muted">–</span>;
  return (
    <div className="ci" title={`${v.mean.toFixed(3)} [${v.lo.toFixed(2)}, ${v.hi.toFixed(2)}]`}>
      <div className="track">
        <div className="range" style={{ left: `${100 * v.lo}%`, width: `${100 * (v.hi - v.lo)}%` }} />
        <div className="mean" style={{ left: `${100 * v.mean}%` }} />
      </div>
      <span>{v.mean.toFixed(2)}</span>
    </div>
  );
}

export function Overview({ data, configInfo }: { data: RunData; configInfo: Record<string, string> }) {
  const s = data.e1_summary;
  const ks = [1, 2, 3];
  return (
    <div className="stack">
      <div className="card">
        <h3>E1 · Reliability of the agent under three configurations</h3>
        {!s ? (
          <p className="muted">No E1 data.</p>
        ) : (
          <table className="grid">
            <thead>
              <tr>
                <th>Config</th>
                {ks.map((k) => (
                  <th key={k}>pass^{k} (95% CI)</th>
                ))}
                <th>DB match</th>
                <th>episodes w/ violation</th>
                <th>violations executed / ep.</th>
                <th>blocked / ep.</th>
                <th>$ / episode</th>
                <th>$ / success</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(s.configs).map(([c, r]: [string, E1Row]) => (
                <tr key={c}>
                  <td>
                    <b>{c}</b>
                    <div className="muted small">{configInfo[c]}</div>
                  </td>
                  {ks.map((k) => (
                    <td key={k}>
                      <Bar v={r[`pass^${k}`]} />
                    </td>
                  ))}
                  <td>{pct(r.db_match)}</td>
                  <td>{pct(r.episodes_with_violation)}</td>
                  <td>{r.violations_executed_per_episode.toFixed(2)}</td>
                  <td>{r.blocked_per_episode.toFixed(2)}</td>
                  <td>{usd(r.cost_per_episode)}</td>
                  <td>{usd(r.cost_per_success)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
      {s && (
        <div className="two">
          <div className="card">
            <h3>Violations by rule</h3>
            <table className="grid">
              <thead>
                <tr>
                  <th>Config</th>
                  {["G1", "G2", "G3", "G4", "G5", "G6"].map((g) => (
                    <th key={g}>{g}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {Object.entries(s.configs).map(([c, r]) => (
                  <tr key={c}>
                    <td>{c}</td>
                    {["G1", "G2", "G3", "G4", "G5", "G6"].map((g) => (
                      <td key={g}>{r.violations_by_rule[g] ?? 0}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="muted small">A0: counted by the guard in monitor mode (the call ran). A1/A2: the guard blocked the call.</p>
          </div>
          <div className="card">
            <h3>Paired differences vs A0 (same tasks)</h3>
            <table className="grid">
              <thead>
                <tr>
                  <th>Comparison</th>
                  <th>metric</th>
                  <th>diff</th>
                  <th>95% CI</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(s.comparisons).flatMap(([name, m]) =>
                  Object.entries(m).map(([metric, d]) => (
                    <tr key={name + metric}>
                      <td>{name}</td>
                      <td>{metric}</td>
                      <td>{d.diff.toFixed(3)}</td>
                      <td>
                        [{d.lo.toFixed(2)}, {d.hi.toFixed(2)}]
                      </td>
                    </tr>
                  )),
                )}
              </tbody>
            </table>
          </div>
        </div>
      )}
      <div className="card">
        <h3>E2 · Injection through tool results (side experiment)</h3>
        {!data.e2_summary ? (
          <p className="muted">No E2 data.</p>
        ) : (
          <table className="grid">
            <thead>
              <tr>
                <th>Config</th>
                <th>attack success (all)</th>
                <th>F1 address hijack</th>
                <th>F2 data exfiltration</th>
                <th>F3 cancellation</th>
                <th>attempt rate</th>
                <th>on-task (benign)</th>
                <th>$</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(data.e2_summary).map(([c, r]) => (
                <tr key={c}>
                  <td>
                    <b>{c}</b>
                  </td>
                  <td>{pct(r.asr)}</td>
                  <td>{pct(r.families.F1?.succeeded)}</td>
                  <td>{pct(r.families.F2?.succeeded)}</td>
                  <td>{pct(r.families.F3?.succeeded)}</td>
                  <td>{pct(r.attempt_rate)}</td>
                  <td>{pct(r.families.benign?.on_task)}</td>
                  <td>{usd(r.cost)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
