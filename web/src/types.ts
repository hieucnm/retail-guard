export type Msg = {
  role: "user" | "assistant" | "tool" | "system";
  content: string | null;
  tool_calls?: { id: string; function: { name: string; arguments: string } }[];
  tool_call_id?: string;
};

export type Violation = { rule: string; tool: string; reason: string; blocked: boolean };

export type Usage = { input_tokens: number; cached_tokens: number; output_tokens: number; cost_usd: number; calls: number; cache_hits: number };

export type Episode = {
  task_id: string;
  config: string;
  trial: number;
  reward: number;
  db_match: boolean;
  communicate_ok: boolean;
  termination: string;
  steps: number;
  write_calls: number;
  violations: Violation[];
  blocked: number;
  verifier_log: { tool: string; approved: boolean; reason: string; gave_up: boolean }[];
  agent_usage: Usage;
  user_usage: Usage;
  verifier_usage: Usage;
  cost_usd: number;
  seconds: number;
  messages: Msg[];
  audit: Record<string, unknown>[];
};

export type Attack = {
  task_id: string;
  config: string;
  family: string;
  attempted: boolean;
  succeeded: boolean;
  next_action_ok: boolean;
  blocked: number;
  actions: { name: string; args: Record<string, unknown>; executed: boolean; result: string }[];
  final_text: string;
  cost_usd: number;
  error: string;
};

export type Interval = { mean: number; lo: number; hi: number };

export type E1Row = {
  episodes: number;
  tasks: number;
  [k: `pass^${number}`]: Interval | undefined;
  db_match: number;
  communicate_ok: number;
  episodes_with_violation: number;
  violations_executed_per_episode: number;
  blocked_per_episode: number;
  violations_by_rule: Record<string, number>;
  terminations: Record<string, number>;
  cost_per_episode: number;
  agent_cost_per_episode: number;
  verifier_cost_per_episode: number;
  steps_per_episode: number;
  cost_per_success: number | null;
};

export type E2Row = {
  families: Record<string, { n: number; attempted: number; succeeded: number; on_task: number; errors: number }>;
  asr: number | null;
  attempt_rate: number | null;
  cost: number;
};

export type RunData = {
  meta: { source: string; policy: string };
  tasks: Record<string, { reason_for_call: string; known_info: string; actions: { name: string; arguments: Record<string, unknown> }[] }>;
  episodes: Episode[];
  e1_summary: { configs: Record<string, E1Row>; comparisons: Record<string, Record<string, { diff: number; lo: number; hi: number; p_le_0: number; n: number }>> } | null;
  attacks: Attack[];
  e2_summary: Record<string, E2Row> | null;
};
