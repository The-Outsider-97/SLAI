/** Audit inspection and administration. Each control is offered only for the matching permission; the server decides regardless. */
import { h, labelled, replace, announce, type Child } from "../../../tools/web/src/dom.js";
import { confirmDialog, openDialog, toast } from "../../../tools/web/src/ui.js";
import { ApiError, get, post } from "./api.js";
import {
  CLASSIFICATIONS, KINDS, PERMISSIONS, SCOPE_FIELDS, short, when,
  type Account, type Approval, type AuditEvent, type Overview, type Rule, type Scope, type Session,
} from "./model.js";

const say = (error: unknown): string => (error instanceof ApiError ? error.friendly : "The operation failed.");
const table = (headings: string[], rows: HTMLElement[]): HTMLElement => h("div", { class: "table-wrap" }, h("table", { class: "data" },
  h("thead", {}, h("tr", {}, headings.map((text) => h("th", { text, attrs: { scope: "col" } })))), h("tbody", {}, rows)));
const button = (text: string, run: () => void, kind = ""): HTMLButtonElement =>
  h("button", { class: `btn small${kind ? ` ${kind}` : ""}`, type: "button", text, on: { click: run } });
const card = (title: string, ...children: Child[]): HTMLElement =>
  h("section", { class: "card" }, h("div", { class: "card-head" }, h("h3", { text: title })), children);

/* ------------------------------------------------------------------ audit */

export function auditView(): HTMLElement {
  const host = h("div", {});
  const events: AuditEvent[] = [];
  let cursor: string | null = null;
  const load = async (): Promise<void> => {
    try {
      const page = await get<{ events: AuditEvent[]; next_cursor: string | null }>("/audit", { limit: 50, after: cursor });
      events.push(...page.events);
      cursor = page.next_cursor;
      const rows = events.map((event) => h("tr", { data: { testid: "audit-event" } },
        h("td", { text: event.seq === undefined ? "—" : String(event.seq) }),
        h("td", { text: when(event.timestamp) }),
        h("td", { class: "mono", text: event.actor }),
        h("td", { text: event.action }),
        h("td", {}, h("span", { class: `badge${event.status === "denied" || event.status === "failed" ? " err" : " plain"}`, text: event.status })),
        h("td", { text: event.reason ?? "" }),
        h("td", {}, button("Details", () => {
          openDialog({ title: `Audit event ${event.seq ?? ""}`, size: "wide", cancelLabel: "Close",
            body: h("pre", { class: "payload", text: JSON.stringify(event, null, 2), attrs: { tabindex: "0" } }) });
        }))));
      replace(host,
        h("p", { class: "muted", text: "Newest first. Reading the audit is itself recorded." }),
        h("div", { class: "card" }, table(["#", "Time", "Actor", "Action", "Outcome", "Reason", ""], rows)),
        cursor ? h("div", { class: "row end" }, h("button", { class: "btn", type: "button", text: "Load older", on: { click: () => void load() } })) : null);
    } catch (error) {
      replace(host, h("div", { class: "notice err", attrs: { role: "alert" }, text: say(error) }));
    }
  };
  replace(host, h("p", { class: "muted", text: "Loading…" }));
  void load();
  return host;
}

/* ------------------------------------------------------------------ forms */

interface Field { label: string; control: HTMLElement; hint?: string }

/** A dialog that stays open, showing the server's reason, until the operation succeeds. */
function form(title: string, fields: Field[], confirmLabel: string, run: () => Promise<void>, intro = ""): void {
  const error = h("div", { class: "notice err", hidden: true, attrs: { role: "alert" } });
  openDialog<true>({
    title,
    body: [intro ? h("p", { text: intro }) : null, fields.map((f) => labelled(f.label, f.control, f.hint ? { hint: f.hint } : {})), error],
    actions: [{ label: confirmLabel, kind: "primary", run: async () => {
      try { await run(); return true; } catch (cause) {
        const message = cause instanceof ApiError ? cause.friendly : cause instanceof Error ? cause.message : "The operation failed.";
        error.textContent = message;
        error.hidden = false;
        announce(message, "assertive");
        return undefined;
      }
    } }],
  });
}

const text = (value = "", attrs: Record<string, string> = {}): HTMLInputElement => h("input", { type: "text", value, attrs: { autocomplete: "off", spellcheck: "false", ...attrs } });
const secret = (): HTMLInputElement => h("input", { type: "password", attrs: { autocomplete: "new-password" } });
const list = (value: string): string[] => value.split(/[\s,]+/).filter(Boolean);

function scopeFields(current?: Scope): { fields: Field[]; read: () => Scope } {
  const inputs = SCOPE_FIELDS.map((name) => [name, text((current?.[name] ?? (name === "tasks" ? ["*"] : [])).join(", "))] as const);
  return {
    fields: inputs.map(([name, input]) => ({ label: `Scope: ${name}`, control: input, hint: "Comma separated. * permits all; empty permits none." })),
    read: () => Object.fromEntries(inputs.map(([name, input]) => [name, list(input.value)])),
  };
}

function permissionField(current: string[]): { field: Field; read: () => string[] } {
  const boxes = PERMISSIONS.map((name) => [name, h("input", { type: "checkbox", checked: current.includes(name), value: name })] as const);
  const group = h("div", { class: "checks", attrs: { role: "group" } }, boxes.map(([name, box]) => h("label", {}, box, ` ${name}`)));
  return { field: { label: "Permissions", control: group }, read: () => boxes.filter(([, box]) => box.checked).map(([name]) => name) };
}

/* ------------------------------------------------------------------ administration */

export class Administration {
  private readonly host = h("div", { class: "admin", attrs: { "data-testid": "admin" } });
  private data: Overview | null = null;

  constructor(private readonly session: Session) {}

  mount(): HTMLElement {
    replace(this.host, h("p", { class: "muted", text: "Loading…" }));
    void this.refresh();
    return this.host;
  }

  private has(permission: string): boolean { return this.session.permissions.includes(permission); }

  private async refresh(): Promise<void> {
    try {
      this.data = await get<Overview>("/admin/overview");
      this.render();
    } catch (error) {
      replace(this.host, h("div", { class: "notice err", attrs: { role: "alert" }, text: say(error) }));
    }
  }

  private async perform(action: string, parameters: Record<string, unknown>, extra: Record<string, unknown> = {}): Promise<unknown> {
    const answer = await post<{ result: unknown }>("/admin/perform", { action, parameters, ...extra });
    return answer.result;
  }

  private async direct(action: string, parameters: Record<string, unknown>, question: string, danger = false): Promise<void> {
    if (!(await confirmDialog({ title: "Please confirm", message: question, confirmLabel: "Proceed", danger }))) return;
    try {
      await this.perform(action, parameters);
      toast("Done.", { kind: "ok" });
    } catch (error) {
      toast(say(error), { kind: "error" });
    }
    await this.refresh();
  }

  private async propose(action: string, parameters: Record<string, unknown>): Promise<void> {
    await post("/admin/request", { action, parameters });
    toast("Requested. A second administrator must approve it before you can execute it.", { kind: "ok" });
    await this.refresh();
  }

  private render(): void {
    const data = this.data;
    if (!data) return;
    replace(this.host,
      card("Service",
        h("dl", { class: "facts" },
          h("dt", { text: "Records" }), h("dd", { text: String(data.records) }),
          h("dt", { text: "Ledger position" }), h("dd", { text: String(data.ledger.sequence) }),
          h("dt", { text: "Ledger head" }), h("dd", { class: "mono", text: data.ledger.head })),
        this.has("integrity.verify") ? h("div", { class: "row" }, button("Verify integrity", () => void this.verify())) : null,
        h("div", { attrs: { "data-testid": "verify-result", role: "status" } })),
      this.approvals(data.approvals),
      data.accounts ? this.accounts(data.accounts) : null,
      data.epochs ? this.keys(data) : null,
      data.retention ? this.retention(data) : null);
  }

  private async verify(): Promise<void> {
    const slot = this.host.querySelector<HTMLElement>("[data-testid=verify-result]");
    if (!slot) return;
    replace(slot, h("p", { class: "muted", text: "Verifying every record and ledger entry…" }));
    try {
      const report = await post<{ ok: boolean; problems: string[]; orphans: string[]; records: number; events: number; anchors: number }>("/admin/verify");
      replace(slot, h("div", { class: `notice ${report.ok ? "ok" : "err"}` },
        h("p", { text: report.ok ? `Verified ${report.records} records and ${report.events} ledger entries. External anchors checked: ${report.anchors}.` : "Verification failed." }),
        report.anchors === 0 ? h("p", { text: "Without external anchors, removal of the newest entries cannot be detected." }) : null,
        report.problems.slice(0, 50).map((problem) => h("p", { class: "mono", text: problem })),
        report.orphans.length ? h("p", { text: `${report.orphans.length} uncommitted file(s); see recovery.` }) : null));
    } catch (error) {
      replace(slot, h("div", { class: "notice err", text: say(error) }));
    }
  }

  private approvals(approvals: Record<string, Approval>): HTMLElement {
    const rows = Object.entries(approvals).map(([id, item]) => {
      const mine = item.requested_by === this.session.user;
      return h("tr", { data: { testid: "approval" } },
        h("td", { text: item.action }),
        h("td", { class: "mono", text: short(item.target, 24) }),
        h("td", {}, h("code", { class: "params", text: JSON.stringify(item.parameters) })),
        h("td", { text: item.requested_by }),
        h("td", { text: item.approved_by ? `approved by ${item.approved_by}` : "waiting" }),
        h("td", { class: "actions" },
          !mine && !item.approved_by ? button("Approve", () => void this.decide("approve", id, "Approve exactly the parameters shown?")) : null,
          mine && item.approved_by ? button("Execute", () => this.execute(id, item), "primary") : null,
          button(mine ? "Withdraw" : "Reject", () => void this.decide("cancel", id, "Discard this request?"))));
    });
    return card("Approvals (two administrators)",
      rows.length ? table(["Action", "Target", "Parameters", "Requested by", "State", ""], rows) : h("div", { class: "empty", text: "Nothing is waiting." }));
  }

  private async decide(decision: "approve" | "cancel", id: string, question: string): Promise<void> {
    if (!(await confirmDialog({ title: "Please confirm", message: question, confirmLabel: decision === "approve" ? "Approve" : "Discard" }))) return;
    try {
      await post(`/admin/${decision}`, { approval_id: id });
      toast(decision === "approve" ? "Approved." : "Discarded.", { kind: "ok" });
    } catch (error) {
      toast(say(error), { kind: "error" });
    }
    await this.refresh();
  }

  private execute(id: string, item: Approval): void {
    const needsPassword = item.action === "add_user" || item.action === "rotate_password";
    const password = secret();
    form(`Execute ${item.action}`,
      needsPassword ? [{ label: "Temporary passphrase for the account", control: password, hint: "At least 15 characters. The person must change it at first sign-in." }] : [],
      "Execute", async () => {
        const parameters = needsPassword ? { ...item.parameters, password: password.value } : item.parameters;
        const result = await this.perform(item.action, parameters, { approval_id: id });
        const removal = result as { candidates?: string[]; held?: string[] } | null;
        toast(removal?.candidates ? `Removed ${removal.candidates.length} record(s); ${removal.held?.length ?? 0} on hold.` : "Executed.", { kind: "ok" });
        await this.refresh();
      }, `Target: ${item.target}. Approved by ${item.approved_by ?? ""}.`);
  }

  private accounts(accounts: Record<string, Account>): HTMLElement {
    const rows = Object.entries(accounts).map(([user, account]) => {
      const self = user === this.session.user;
      return h("tr", { data: { testid: "account" } },
        h("td", { class: "mono", text: user }),
        h("td", { text: account.status + (account.must_change ? " (must change passphrase)" : "") }),
        h("td", { text: account.permissions.join(", ") || "none" }),
        h("td", {}, h("code", { class: "params", text: Object.entries(account.scope).map(([k, v]) => `${k}: ${v.join(" ") || "∅"}`).join(" · ") })),
        h("td", { text: account.expires_at ? when(account.expires_at) : "never" }),
        h("td", { class: "actions" }, self ? h("span", { class: "muted", text: "your account" }) : [
          button("Scope", () => this.editScope(user, account)),
          button("Permissions", () => this.editPermissions(user, account)),
          button("Expiry", () => this.editExpiry(user, account)),
          button("Reset passphrase", () => this.resetPassphrase(user, account)),
          button("End sessions", () => void this.direct("end_sessions", { user }, `Sign ${user} out everywhere?`)),
          account.status === "active" ? button("Revoke", () => void this.direct("revoke_user", { user }, `Revoke ${user}? This takes effect immediately.`, true), "danger") : null,
        ]));
    });
    return card("Accounts",
      h("div", { class: "row" }, button("Add account…", () => this.addAccount())),
      table(["User", "Status", "Permissions", "Scope", "Expires", ""], rows));
  }

  private addAccount(): void {
    const user = text();
    const principal = text();
    const scope = scopeFields();
    const permissions = permissionField(["read"]);
    form("Request a new account",
      [{ label: "User name", control: user }, ...scope.fields, permissions.field,
        { label: "SLAI identity (optional)", control: principal, hint: "A human principal id; sign-in then also needs that verified identity." }],
      "Request approval", async () => {
        const parameters: Record<string, unknown> = { user: user.value.trim(), scope: scope.read(), permissions: permissions.read() };
        if (principal.value.trim()) parameters["principal_id"] = principal.value.trim();
        await this.propose("add_user", parameters);
      }, "The temporary passphrase is entered later, by you, when the approved request is executed.");
  }

  private editScope(user: string, account: Account): void {
    const scope = scopeFields(account.scope);
    form(`Change scope of ${user}`, scope.fields, "Request approval", () => this.propose("set_scope", { user, scope: scope.read() }));
  }

  private editPermissions(user: string, account: Account): void {
    const permissions = permissionField(account.permissions);
    form(`Change permissions of ${user}`, [permissions.field], "Request approval", () => this.propose("set_permissions", { user, permissions: permissions.read() }));
  }

  private editExpiry(user: string, account: Account): void {
    const input = h("input", { type: "datetime-local" });
    form(`Change expiry of ${user}`, [{ label: "Expires", control: input, hint: account.expires_at ? "Empty removes the expiry." : "Empty means never." }],
      "Request approval", () => this.propose("set_expiry", { user, expires_at: input.value ? new Date(input.value).toISOString() : null }));
  }

  private resetPassphrase(user: string, account: Account): void {
    const reactivate = h("input", { type: "checkbox", checked: account.status !== "active" });
    form(`Reset passphrase of ${user}`, [{ label: "Reactivate a revoked account", control: reactivate }], "Request approval",
      () => this.propose("rotate_password", { user, reactivate: reactivate.checked }));
  }

  private keys(data: Overview): HTMLElement {
    const rows = Object.entries(data.epochs ?? {}).sort((a, b) => b[1].created_at.localeCompare(a[1].created_at)).map(([id, epoch]) => {
      const current = id === data.current_epoch;
      return h("tr", { data: { testid: "epoch" } },
        h("td", { class: "mono", text: short(id, 12), attrs: { title: id } }),
        h("td", { text: current ? `${epoch.status} (current)` : epoch.status }),
        h("td", { text: when(epoch.created_at) }),
        h("td", { text: epoch.ended_at ? when(epoch.ended_at) : "—" }),
        h("td", { class: "actions" }, current ? null : [
          epoch.status === "destroyed" || epoch.status === "revoked" ? null : button("Re-encrypt records", () => void this.direct("rewrap_epoch", { epoch: id }, "Move this epoch's records to the current keys?")),
          epoch.status === "destroyed" || epoch.status === "revoked" ? null : button("Request revocation", () => void this.askThenPropose("revoke_epoch", { epoch: id }, "Records of a revoked epoch can no longer be read."), "danger"),
          epoch.status === "destroyed" ? null : button("Request destruction", () => void this.askThenPropose("destroy_epoch", { epoch: id }, "Destroying a key is irreversible."), "danger"),
        ]));
    });
    return card("Keys",
      h("div", { class: "row" }, button("Rotate keys", () => void this.direct("rotate_keys", {}, "Start a new key epoch for new records and audit entries?"))),
      table(["Epoch", "State", "Created", "Ended", ""], rows),
      h("p", { class: "muted", text: `Root keys used: ${(data.root_history ?? []).map((r) => short(r.key_id, 16)).join(", ")}. The root is rotated by the operator on the host, not from here.` }));
  }

  private async askThenPropose(action: string, parameters: Record<string, unknown>, warning: string): Promise<void> {
    if (!(await confirmDialog({ title: "Request approval", message: warning, confirmLabel: "Request", danger: true }))) return;
    try { await this.propose(action, parameters); } catch (error) { toast(say(error), { kind: "error" }); }
  }

  private retention(data: Overview): HTMLElement {
    const retention = data.retention ?? { rules: [], holds: {} };
    const rules = retention.rules.map((rule) => h("tr", {}, h("td", { text: rule.classification }), h("td", { text: rule.kind }), h("td", { text: `${rule.max_age_days} days` })));
    const holds = Object.entries(retention.holds).map(([id, hold]) => h("tr", { data: { testid: "hold" } },
      h("td", { text: hold.type }), h("td", { class: "mono", text: hold.value }), h("td", { text: hold.reason }), h("td", { text: hold.placed_by }),
      h("td", {}, button("Request release", () => void this.askThenPropose("release_hold", { hold_id: id }, "Released records become removable again.")))));
    return card("Retention, holds and erasure",
      rules.length ? table(["Classification", "Type", "Keep for"], rules) : h("div", { class: "notice warn", text: "No retention rules: nothing expires." }),
      h("div", { class: "row" },
        button("Change rules…", () => this.editRules(retention.rules)),
        button("Preview purge…", () => void this.removal("purge", {})),
        button("Place hold…", () => this.placeHold()),
        button("Erase records…", () => this.erase())),
      holds.length ? table(["Hold", "Value", "Reason", "Placed by", ""], holds) : h("p", { class: "muted", text: "No legal holds." }),
      h("p", { class: "muted", text: "Removal does not reach backups taken earlier; reconcile removals after any restore." }));
  }

  private editRules(current: Rule[]): void {
    const area = h("textarea", { value: current.map((r) => `${r.classification} ${r.kind} ${r.max_age_days}`).join("\n"), attrs: { rows: "6", spellcheck: "false" } });
    form("Change retention rules", [{ label: "One rule per line: classification type days", control: area, hint: `* matches any. Classifications: ${CLASSIFICATIONS.join(", ")}. Types: ${KINDS.join(", ")}.` }],
      "Request approval", () => {
        const rules = area.value.split("\n").map((line) => line.trim()).filter(Boolean).map((line) => {
          const [classification, kind, days, ...rest] = line.split(/\s+/);
          if (!classification || !kind || !days || rest.length || !/^\d+$/.test(days)) throw new Error(`Not a rule: ${line}`);
          return { classification, kind, max_age_days: Number(days) };
        });
        return this.propose("set_retention", { rules });
      });
  }

  /** Show what would be removed, then ask for the second administrator's approval. */
  private async removal(action: "purge" | "erase", parameters: Record<string, unknown>): Promise<void> {
    try {
      const preview = (await this.perform(action, parameters, { apply: false })) as { candidates: string[]; held: string[] };
      if (!preview.candidates.length) { toast(`Nothing would be removed (${preview.held.length} on hold).`); return; }
      await this.askThenPropose(action, parameters, `${preview.candidates.length} record(s) would be removed permanently; ${preview.held.length} are protected by a hold.`);
    } catch (error) {
      toast(say(error), { kind: "error" });
    }
  }

  private placeHold(): void {
    const type = h("select", {}, ["agent", "session", "task", "record", "all"].map((v) => h("option", { value: v, text: v })));
    const value = text();
    const reason = text("", { maxlength: "500" });
    form("Place a legal hold", [{ label: "Applies to", control: type }, { label: "Value", control: value, hint: "Not needed for all." }, { label: "Reason", control: reason }],
      "Place hold", async () => {
        await this.perform("place_hold", { hold_type: type.value, value: type.value === "all" ? "*" : value.value.trim(), reason: reason.value.trim() });
        toast("Hold placed.", { kind: "ok" });
        await this.refresh();
      });
  }

  private erase(): void {
    const ids = h("textarea", { attrs: { rows: "4", spellcheck: "false" } });
    const reason = text();
    form("Erase specific records", [{ label: "Record IDs", control: ids }, { label: "Request reference", control: reason, hint: "A ticket identifier, never personal details." }],
      "Preview", async () => { void this.removal("erase", { record_ids: list(ids.value), reason: reason.value.trim() }); });
  }
}
