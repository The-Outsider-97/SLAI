/** The left panel: every country, ocean, island and drawn feature in a searchable list. A click selects (while browsing) or adds to the edit selection. */
import { h, replace } from "../../../tools/web/src/dom.js";
import { compareText, plural } from "../../../tools/web/src/util.js";
import type { WorldModel } from "./model.js";
import type { Editor } from "./editor.js";

export type Group = "country" | "ocean" | "islands" | "features";
const GROUPS: ReadonlyArray<{ group: Group; label: string }> = [
  { group: "country", label: "Countries" }, { group: "ocean", label: "Oceans" }, { group: "islands", label: "Islands" }, { group: "features", label: "Drawn" },
];
const LIMIT = 300;

export interface ExplorerHost {
  model: WorldModel;
  editor: Editor;
  browsing(): ReadonlySet<number>;
  pick(group: Group, id: number): void;
}

interface Row { id: number; name: string; meta: string }

export class Explorer {
  readonly el: HTMLElement;
  group: Group = "country";
  private query = "";
  private readonly list = h("div", { class: "list", attrs: { role: "list", "aria-label": "Places" } });
  private readonly count = h("span", { class: "muted" });
  private readonly tabs = new Map<Group, HTMLButtonElement>();
  private readonly search = h("input", { type: "search", placeholder: "Find a country, island or name", attrs: { "aria-label": "Search places", autocomplete: "off" } });

  constructor(private readonly host: ExplorerHost) {
    const tabs = h("div", { class: "seg", attrs: { role: "group", "aria-label": "Kind of place" } }, GROUPS.map(({ group, label }) => {
      const b = h("button", { type: "button", attrs: { "aria-pressed": String(group === this.group) }, on: { click: () => this.setGroup(group) } }, label);
      this.tabs.set(group, b);
      return b;
    }));
    this.search.addEventListener("input", () => { this.query = this.search.value.trim().toLowerCase(); this.sync(); });
    this.el = h("div", { class: "explorer" }, h("div", { class: "field" }, this.search), tabs, h("div", { class: "row between" }, h("span", { class: "label", text: "Places" }), this.count), this.list);
    this.sync();
  }

  setGroup(group: Group): void {
    this.group = group;
    for (const [g, b] of this.tabs) b.setAttribute("aria-pressed", String(g === group));
    this.sync();
  }

  private rows(): Row[] {
    const m = this.host.model;
    if (this.group === "country" || this.group === "ocean") {
      return m.territories(this.group).map((f) => { const s = m.stats.get(f.id); return { id: f.id, name: m.name(f.id), meta: s ? `${(s.area * 100).toFixed(s.area < 0.001 ? 3 : 2)}%` : "" }; });
    }
    if (this.group === "islands") {
      return [...m.landmasses].sort((a, b) => b.cells - a.cells || compareText(a.name, b.name)).map((l) => ({ id: l.id, name: m.landmassName(l.id), meta: l.type }));
    }
    return m.vectors().sort((a, b) => compareText(a.type, b.type) || compareText(a.name, b.name)).map((f) => ({ id: f.id, name: m.name(f.id), meta: f.type + (f.deleted ? " · deleted" : "") }));
  }

  sync(): void {
    const e = this.host.editor, marked = this.group === "islands" && e.active ? e.landmasses : e.active ? e.selected : this.host.browsing();
    const all = this.rows().filter((r) => !this.query || r.name.toLowerCase().includes(this.query));
    this.count.textContent = plural(all.length, "result");
    const shown = all.slice(0, LIMIT);
    replace(this.list,
      shown.length ? shown.map((r) => h("button", { class: "item", type: "button", attrs: { role: "listitem", "aria-pressed": String(marked.has(r.id)) }, on: { click: () => this.host.pick(this.group, r.id) } },
        h("span", { class: "grow", text: r.name }), h("span", { class: "muted", text: r.meta }))) : h("p", { class: "empty", text: this.query ? "Nothing matches that." : "Nothing here yet." }),
      all.length > LIMIT ? h("p", { class: "muted", text: `Showing the first ${LIMIT}. Search to narrow the list.` }) : null);
  }
}
