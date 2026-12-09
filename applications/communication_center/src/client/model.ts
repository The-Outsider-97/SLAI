/** Shapes the backend returns, and small formatting helpers. */

export const KINDS = ["request", "response", "event", "task", "audit", "provenance", "governance", "security", "learning", "transaction", "diagnostic", "experiment_evidence"];
export const CLASSIFICATIONS = ["internal", "confidential", "restricted"];
export const PERMISSIONS = ["read", "export", "audit.read", "accounts.manage", "keys.manage", "retention.manage", "integrity.verify"];
export const SCOPE_FIELDS = ["agents", "sessions", "tasks", "kinds", "classifications"] as const;

export type Scope = Record<string, string[]>;

export interface Session { user: string; permissions: string[]; scope: Scope; must_change: boolean }

export interface Message {
  schema: string; id: string; timestamp: string; sender: string; recipient: string; kind: string;
  payload: Record<string, unknown>; session_id: string; task_id: string | null; correlation_id: string | null; classification: string;
}

export interface Integrity { epoch: string; delivery: string | null; sha256: string; integrity: string }

export interface Page { records: Message[]; next_cursor: string | null; metadata: Record<string, Integrity> }

export interface AuditEvent {
  seq?: number; id: string; timestamp: string; actor: string; action: string; status: string; reason?: string;
  details: Record<string, unknown>;
}

export interface Approval {
  action: string; target: string; parameters: Record<string, unknown>; requested_by: string; approved_by: string | null; expires: number;
}

export interface Account {
  status: string; scope: Scope; permissions: string[]; expires_at: string | null; principal_id: string | null; must_change: boolean;
}

export interface Hold { type: string; value: string; reason: string; placed_by: string; placed_at: string }
export interface Rule { classification: string; kind: string; max_age_days: number }

export interface Overview {
  revision: number; records: number; ledger: { sequence: number; head: string };
  approvals: Record<string, Approval>;
  accounts?: Record<string, Account>;
  current_epoch?: string;
  epochs?: Record<string, { status: string; created_at: string; ended_at: string | null; signer_key_id: string }>;
  root_history?: { key_id: string; from_seq: number }[];
  retention?: { rules: Rule[]; holds: Record<string, Hold> };
}

export const when = (iso: string): string => {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? iso : date.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "medium" });
};

export const short = (value: string, length = 10): string => (value.length > length ? `${value.slice(0, length)}…` : value);
