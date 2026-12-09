/** Communication history: filters, timeline, agent graph, session reconstruction, message detail and export.
 *  Everything shown comes from the last authorised queries; the graph and session views say how many records they were built from. */
import { h, labelled, replace, s, announce } from "../../../tools/web/src/dom.js";
import { openDialog, saveBlob, toast } from "../../../tools/web/src/ui.js";
import { ApiError, download, get } from "./api.js";
import { CLASSIFICATIONS, KINDS, short, when, type Message, type Page, type Session } from "./model.js";

export type RecordsView = "timeline" | "graph" | "sessions";

const PAGE = 50;
const WHOLE_LIMIT = 1000;

const FIELDS: { name: string; label: string; kind: "text" | "select" | "time"; options?: string[] }[] = [
  { name: "agent", label: "Agent (either side)", kind: "text" },
  { name: "sender", label: "Sender", kind: "text" },
  { name: "recipient", label: "Recipient", kind: "text" },
  { name: "session", label: "Session", kind: "text" },
  { name: "task", label: "Task", kind: "text" },
  { name: "correlation", label: "Correlation ID", kind: "text" },
  { name: "record_id", label: "Record ID", kind: "text" },
  { name: "kind", label: "Type", kind: "select", options: KINDS },
  { name: "classification", label: "Classification", kind: "select", options: CLASSIFICATIONS },
  { name: "since", label: "From", kind: "time" },
  { name: "until", label: "Until", kind: "time" },
  { name: "order", label: "Order", kind: "select", options: ["asc", "desc"] },
];

export class Records {
  private filters: Record<string, string> = { order: "desc" };
  private rows: Message[] = [];
  private meta: Page["metadata"] = {};
  private cursor: string | null = null;
  private loaded = false;
  private busy = false;
  private problem = "";
  private view: RecordsView = "timeline";
  private selectedSession = "";
  private readonly host = h("div", { class: "records" });
  private readonly output = h("div", { class: "records-output" });
  private readonly status = h("p", { class: "muted", attrs: { role: "status", "data-testid": "record-count" } });
  private readonly controls = new Map<string, HTMLInputElement | HTMLSelectElement>();

  constructor(private readonly session: Session) {
    this.host.append(this.filterBar(), this.status, this.output);
  }

  mount(view: RecordsView): HTMLElement {
    this.view = view;
    this.render();
    if (!this.loaded && !this.busy) void this.load(false);
    return this.host;
  }

  private filterBar(): HTMLElement {
    const grid = h("div", { class: "filter-grid" });
    for (const field of FIELDS) {
      let control: HTMLInputElement | HTMLSelectElement;
      if (field.kind === "select") {
        control = h("select", { attrs: { name: field.name } },
          field.name === "order" ? null : h("option", { value: "", text: "Any" }),
          (field.options ?? []).map((value) => h("option", { value, text: field.name === "order" ? (value === "asc" ? "Oldest first" : "Newest first") : value })));
        control.value = this.filters[field.name] ?? "";
      } else {
        control = h("input", { type: field.kind === "time" ? "datetime-local" : "text", attrs: { name: field.name, autocomplete: "off", spellcheck: "false" } });
      }
      this.controls.set(field.name, control);
      grid.append(labelled(field.label, control));
    }
    const form = h("form", { class: "card filters", on: { submit: (event) => { event.preventDefault(); this.readControls(); void this.load(false); } } },
      grid,
      h("div", { class: "row end" },
        h("button", { class: "btn ghost", type: "button", text: "Clear", on: { click: () => { this.setFilters({}); void this.load(false); } } }),
        this.session.permissions.includes("export")
          ? h("button", { class: "btn", type: "button", text: "Export…", attrs: { "data-testid": "export" }, on: { click: () => this.exportDialog() } }) : null,
        h("button", { class: "btn primary", type: "submit", text: "Search" })));
    return form;
  }

  private readControls(): void {
    const next: Record<string, string> = {};
    for (const [name, control] of this.controls) {
      let value = control.value.trim();
      if (value && (name === "since" || name === "until")) value = new Date(value).toISOString();
      if (value) next[name] = value;
    }
    this.filters = next;
  }

  private setFilters(values: Record<string, string>): void {
    this.filters = { order: "desc", ...values };
    for (const [name, control] of this.controls) control.value = this.filters[name] ?? "";
  }

  private async load(more: boolean, whole = false): Promise<void> {
    if (this.busy) return;
    this.busy = true;
    this.problem = "";
    if (!more) { this.rows = []; this.meta = {}; this.cursor = null; }
    this.render();
    try {
      do {
        const query: Record<string, string | number> = { ...this.filters, limit: whole ? 200 : PAGE };
        if (this.cursor) query["after"] = this.cursor;
        const page = await get<Page>("/records", query);
        this.rows.push(...page.records);
        Object.assign(this.meta, page.metadata);
        this.cursor = page.next_cursor;
      } while (whole && this.cursor && this.rows.length < WHOLE_LIMIT);
      this.loaded = true;
    } catch (error) {
      this.problem = error instanceof ApiError ? error.friendly : "The search failed.";
    } finally {
      this.busy = false;
      this.render();
    }
  }

  private render(): void {
    this.status.textContent = this.busy ? "Loading…" : this.problem ? "" :
      `${this.rows.length} record${this.rows.length === 1 ? "" : "s"} loaded${this.cursor ? ", more are available" : ""}. Each retrieval is audited.`;
    const parts: HTMLElement[] = [];
    if (this.problem) parts.push(h("div", { class: "notice err", attrs: { role: "alert" }, text: this.problem }));
    else if (!this.busy && !this.rows.length) parts.push(h("div", { class: "empty", text: "No records within your scope match this search." }));
    else if (this.rows.length) {
      if (this.view === "timeline") parts.push(this.timeline(this.rows));
      else if (this.view === "graph") parts.push(this.graph());
      else parts.push(this.sessions());
    }
    if (this.cursor && !this.busy) {
      parts.push(h("div", { class: "row end" }, h("button", { class: "btn", type: "button", text: "Load more", on: { click: () => void this.load(true) } })));
    }
    replace(this.output, parts);
  }

  private badge(classification: string): HTMLElement {
    return h("span", { class: `badge cls-${classification}`, text: classification });
  }

  private timeline(rows: Message[]): HTMLElement {
    const body = h("tbody", {});
    for (const record of rows) {
      const meta = this.meta[record.id];
      body.append(h("tr", { data: { testid: "record" } },
        h("td", { text: when(record.timestamp) }),
        h("td", {}, h("span", { class: "mono", text: record.sender }), " → ", h("span", { class: "mono", text: record.recipient })),
        h("td", { text: record.kind }),
        h("td", {}, this.badge(record.classification)),
        h("td", { class: "mono", text: short(record.session_id, 18), attrs: { title: record.session_id } }),
        h("td", { text: meta?.delivery ?? "recorded" }),
        h("td", {}, h("button", { class: "btn small", type: "button", text: "Details", attrs: { "aria-label": `Details of ${record.id}` }, on: { click: () => this.detail(record) } }))));
    }
    return h("div", { class: "table-wrap card" }, h("table", { class: "data" },
      h("thead", {}, h("tr", {}, ["Time", "Sender → recipient", "Type", "Classification", "Session", "Delivery", ""].map((text) => h("th", { text, attrs: { scope: "col" } })))),
      body));
  }

  private detail(record: Message): void {
    const meta = this.meta[record.id];
    const rows: [string, string][] = [
      ["Record ID", record.id], ["Time (UTC)", record.timestamp], ["Sender", record.sender], ["Recipient", record.recipient],
      ["Type", record.kind], ["Classification", record.classification], ["Session", record.session_id],
      ["Task", record.task_id ?? "—"], ["Correlation ID", record.correlation_id ?? "—"],
      ["Integrity", meta ? `${meta.integrity} (signature and ledger digest checked on this retrieval)` : "unknown"],
      ["SHA-256", meta?.sha256 ?? "—"], ["Key epoch", meta?.epoch ?? "—"], ["Delivery", meta?.delivery ?? "recorded only"],
    ];
    let handle: { close(): void } | null = null;
    const jump = (label: string, name: string, value: string | null): HTMLElement | null => value
      ? h("button", { class: "btn small", type: "button", text: label, on: { click: () => { handle?.close(); this.setFilters({ [name]: value, order: "asc" }); void this.load(false, true); } } })
      : null;
    handle = openDialog({
      title: "Message", size: "wide", cancelLabel: "Close",
      body: [
        h("dl", { class: "facts", attrs: { "data-testid": "detail" } }, rows.map(([term, value]) => [h("dt", { text: term }), h("dd", { class: "mono", text: value })])),
        h("h3", { text: "Content" }),
        h("pre", { class: "payload", text: JSON.stringify(record.payload, null, 2), attrs: { tabindex: "0" } }),
        h("div", { class: "row" }, jump("Whole session", "session", record.session_id), jump("Same task", "task", record.task_id), jump("Same correlation", "correlation", record.correlation_id)),
      ],
    });
  }

  private graph(): HTMLElement {
    const agents = [...new Set(this.rows.flatMap((r) => [r.sender, r.recipient]))].sort();
    const edges = new Map<string, number>();
    for (const r of this.rows) edges.set(`${r.sender}\u0000${r.recipient}`, (edges.get(`${r.sender}\u0000${r.recipient}`) ?? 0) + 1);
    const size = 640, centre = size / 2, radius = size / 2 - 90;
    const at = (name: string): [number, number] => {
      const angle = (agents.indexOf(name) / agents.length) * 2 * Math.PI - Math.PI / 2;
      return [centre + radius * Math.cos(angle), centre + radius * Math.sin(angle)];
    };
    const svg = s("svg", { class: "agent-graph", attrs: { viewBox: `0 0 ${size} ${size}`, role: "img", "aria-label": `Communication between ${agents.length} participants; the table below lists the same numbers.`, "data-testid": "graph" } },
      s("defs", {}, s("marker", { attrs: { id: "arrow", viewBox: "0 0 10 10", refX: "9", refY: "5", markerWidth: "7", markerHeight: "7", orient: "auto-start-reverse" } },
        s("path", { class: "arrow-head", attrs: { d: "M0 0 L10 5 L0 10 z" } }))));
    const most = Math.max(...edges.values());
    for (const [key, count] of edges) {
      const [from, to] = key.split("\u0000") as [string, string];
      const [x1, y1] = at(from), [x2, y2] = at(to);
      const width = String(1 + (4 * count) / most);
      let path: string;
      if (from === to) path = `M ${x1 - 8} ${y1 - 12} C ${x1 - 45} ${y1 - 60}, ${x1 + 45} ${y1 - 60}, ${x1 + 8} ${y1 - 12}`;
      else {
        const dx = x2 - x1, dy = y2 - y1, length = Math.hypot(dx, dy) || 1;
        const sx = x1 + (dx / length) * 16, sy = y1 + (dy / length) * 16, ex = x2 - (dx / length) * 18, ey = y2 - (dy / length) * 18;
        path = `M ${sx} ${sy} Q ${(sx + ex) / 2 - (dy / length) * 26} ${(sy + ey) / 2 + (dx / length) * 26} ${ex} ${ey}`;
      }
      svg.append(s("path", { class: "edge", attrs: { d: path, "stroke-width": width, fill: "none", "marker-end": "url(#arrow)" } }, s("title", { text: `${from} → ${to}: ${count}` })));
    }
    for (const name of agents) {
      const [x, y] = at(name);
      const open = (): void => { this.setFilters({ agent: name }); void this.load(false); };
      svg.append(s("g", { class: "node", attrs: { tabindex: "0", role: "button", "aria-label": `Show messages of ${name}` },
        on: { click: open, keydown: (event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); open(); } } } },
        s("circle", { attrs: { cx: x, cy: y, r: 13 } }),
        s("text", { text: short(name, 22), attrs: { x, y: y + (y > centre ? 30 : -22), "text-anchor": "middle" } }, ), s("title", { text: name })));
    }
    const table = h("table", { class: "data" }, h("thead", {}, h("tr", {}, ["From", "To", "Messages"].map((text) => h("th", { text, attrs: { scope: "col" } })))),
      h("tbody", {}, [...edges].sort((a, b) => b[1] - a[1]).map(([key, count]) => {
        const [from, to] = key.split("\u0000") as [string, string];
        return h("tr", {}, h("td", { class: "mono", text: from }), h("td", { class: "mono", text: to }), h("td", { text: String(count) }));
      })));
    return h("div", { class: "card" },
      h("p", { class: "muted", text: `Built from the ${this.rows.length} records loaded above${this.cursor ? " (not the whole result: use Load more)" : ""}. Select a participant to filter.` }),
      svg, h("div", { class: "table-wrap" }, table));
  }

  private sessions(): HTMLElement {
    const groups = new Map<string, Message[]>();
    for (const record of this.rows) {
      const list = groups.get(record.session_id) ?? [];
      list.push(record);
      groups.set(record.session_id, list);
    }
    if (!groups.has(this.selectedSession)) this.selectedSession = groups.keys().next().value ?? "";
    const list = h("ul", { class: "session-list", attrs: { "aria-label": "Sessions in the loaded records" } },
      [...groups].map(([id, items]) => h("li", {}, h("button", {
        class: `session-item${id === this.selectedSession ? " active" : ""}`, type: "button", attrs: { "aria-pressed": id === this.selectedSession ? "true" : "false" },
        on: { click: () => { this.selectedSession = id; this.render(); } },
      }, h("span", { class: "mono clip", text: id }), h("span", { class: "badge plain", text: String(items.length) })))));
    const chosen = [...(groups.get(this.selectedSession) ?? [])].sort((a, b) => a.timestamp.localeCompare(b.timestamp));
    const tasks = new Map<string, Message[]>();
    for (const record of chosen) {
      const key = record.task_id ?? "";
      tasks.set(key, [...(tasks.get(key) ?? []), record]);
    }
    const start = chosen[0]?.timestamp ?? "";
    const complete = this.filters["session"] === this.selectedSession && !this.cursor && Object.keys(this.filters).every((k) => k === "session" || k === "order");
    const detail = h("div", { class: "session-detail", attrs: { "data-testid": "session-detail" } },
      h("div", { class: "row" },
        h("h3", { class: "grow mono clip", text: this.selectedSession }),
        h("button", { class: "btn small", type: "button", text: "Load whole session", on: { click: () => { this.setFilters({ session: this.selectedSession, order: "asc" }); void this.load(false, true); } } })),
      h("p", { class: "muted", text: complete ? "Every record of this session that your scope allows." : "Only the records loaded so far; load the whole session to reconstruct it." }),
      [...tasks].map(([task, items]) => h("section", { class: "card task" },
        h("h4", { text: task ? `Task ${task}` : "Without a task" }),
        h("ol", { class: "steps" }, items.map((record) => {
          const replyTo = record.correlation_id ? chosen.find((other) => other.id !== record.id && other.correlation_id === record.correlation_id && other.timestamp < record.timestamp) : undefined;
          return h("li", {},
            h("span", { class: "mono muted", text: `+${Math.max(0, (Date.parse(record.timestamp) - Date.parse(start)) / 1000).toFixed(3)} s` }),
            h("span", { class: "grow" }, `${record.sender} → ${record.recipient} · ${record.kind}`, replyTo ? h("span", { class: "muted", text: ` · continues ${replyTo.kind} ${short(replyTo.id, 8)}` }) : null),
            this.badge(record.classification),
            h("button", { class: "btn small", type: "button", text: "Details", on: { click: () => this.detail(record) } }));
        })))));
    return h("div", { class: "sessions" }, list, detail);
  }

  private exportDialog(): void {
    this.readControls();
    const first = h("input", { type: "password", attrs: { autocomplete: "new-password", minlength: "15" } });
    const second = h("input", { type: "password", attrs: { autocomplete: "new-password" } });
    const error = h("div", { class: "notice err", hidden: true, attrs: { role: "alert" } });
    const fail = (message: string): undefined => { error.textContent = message; error.hidden = false; announce(message, "assertive"); return undefined; };
    openDialog<true>({
      title: "Export as encrypted SLDC", size: "narrow",
      body: [
        h("p", { text: "Exports every record within your scope that matches the current filters, signed by the service and encrypted with a passphrase you choose. The export is audited." }),
        labelled("Export passphrase", first, { hint: "At least 15 characters. It cannot be recovered." }),
        labelled("Repeat passphrase", second),
        error,
      ],
      actions: [{ label: "Export", kind: "primary", run: async () => {
        if (first.value.length < 15) return fail("Use at least 15 characters.");
        if (first.value !== second.value) return fail("The passphrases differ.");
        const filters = { ...this.filters };
        delete filters["order"];
        try {
          const file = await download("/export", { passphrase: first.value, filters });
          saveBlob(file.blob, "slai-communication-export.sldc");
          toast(`Exported ${file.records} record${file.records === 1 ? "" : "s"}.`, { kind: "ok" });
          return true;
        } catch (cause) {
          return fail(cause instanceof ApiError ? cause.friendly : "The export failed.");
        }
      } }],
    });
  }
}
