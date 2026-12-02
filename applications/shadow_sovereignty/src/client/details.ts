/** The right panel while browsing: what the selected place is, what the SLAI Spatial Agent says about its surroundings, and the way into Edit. */
import { h, replace } from "../../../tools/web/src/dom.js";
import { glyph } from "../../../tools/web/src/icons.js";
import { promptDialog } from "../../../tools/web/src/ui.js";
import { plural } from "../../../tools/web/src/util.js";
import { api } from "./api.js";
import { isTerritory, type WorldModel } from "./model.js";
import type { ConnectedReply, LonLat, NearbyReply, PartsReply } from "./types.js";
import { messageOf } from "./editor.js";

export interface DetailsHost {
  model: WorldModel;
  nearbyDegrees(): number;
  focusOn(at: LonLat | null): void;
  /** Open Edit with this territory (or island) selected. */
  editThis(kind: "territory" | "island", id: number): void;
  rename(id: number): Promise<void>;
  select(id: number): void;
  openAgent(): void;
}

export class Details {
  readonly el = h("div", { class: "details" });
  private focus: { kind: "territory" | "island"; id: number } | null = null;
  private token = 0;

  constructor(private readonly host: DetailsHost) { this.show(null); }

  show(target: { kind: "territory" | "island"; id: number } | null): void {
    this.focus = target;
    this.render();
  }

  /** Re-draw after the world changed (a rename, a merge), keeping the focus if it still exists. */
  refresh(): void {
    const f = this.focus;
    if (f?.kind === "territory" && !this.host.model.isActive(f.id)) this.focus = null;
    this.render();
  }

  private render(): void {
    const f = this.focus;
    this.token++;
    if (!f) return replace(this.el, h("div", { class: "empty" }, glyph("pin"), h("h3", { text: "Pick a place" }), h("p", { text: "Click a country, ocean or island on the map, or choose one in the list." })));
    if (f.kind === "island") return this.island(f.id);
    this.territory(f.id);
  }

  private island(id: number): void {
    const m = this.host.model, l = m.landmasses.find((x) => x.id === id);
    if (!l) return;
    const owners = m.ownersOfLandmass(id);
    replace(this.el,
      h("div", { class: "title" }, h("span", { class: "badge plain", text: l.type }), h("h2", { text: m.landmassName(id) })),
      h("dl", { class: "facts" }, h("dt", { text: "Land cells" }), h("dd", { text: l.cells.toLocaleString() }), h("dt", { text: "Owned by" }), h("dd", { text: owners.map((o) => m.name(o.id)).join(", ") || "nobody" })),
      h("p", { class: "muted", text: "Island and continent names come from the atlas itself. What you can change is which country owns them." }),
      h("div", { class: "row" },
        h("button", { class: "btn", type: "button", on: { click: () => this.host.focusOn(l.anchor) } }, glyph("search"), "Show on the map"),
        h("button", { class: "btn primary", type: "button", on: { click: () => this.host.editThis("island", id) } }, glyph("edit"), "Assign to a country…")));
  }

  private territory(id: number): void {
    const m = this.host.model, f = m.feature(id);
    if (!f) return;
    const s = m.stats.get(id);
    const parts = h("div", { class: "parts" }), near = h("div", { class: "agent-box" }, h("p", { class: "muted", text: "Asking the SLAI Spatial Agent…" }));
    const facts: Array<[string, string]> = [["Kind", f.type === "ocean" ? "Ocean region" : f.geometry ? f.type : "Country"], ["Status", f.status]];
    if (s) facts.push(["Share of the planet", `${(s.area * 100).toFixed(s.area < 0.001 ? 4 : 2)}%`], ["Cells", s.cells.toLocaleString()], ["Centre", lonLat(s.centroid)]);
    replace(this.el,
      h("div", { class: "title" }, h("span", { class: "badge plain", text: f.type }), h("h2", { text: m.name(id) })),
      f.description ? h("p", { class: "muted", text: f.description }) : null,
      h("dl", { class: "facts" }, facts.flatMap(([k, v]) => [h("dt", { text: k }), h("dd", { text: v })])),
      h("div", { class: "row" },
        h("button", { class: "btn", type: "button", on: { click: () => this.host.focusOn(m.centroid(id)) } }, glyph("search"), "Show on the map"),
        h("button", { class: "btn", type: "button", on: { click: () => void this.host.rename(id) } }, glyph("edit"), "Rename"),
        h("button", { class: "btn primary", type: "button", on: { click: () => this.host.editThis("territory", id) } }, glyph("settings"), "Edit")),
      isTerritory(f) ? h("section", { class: "card" }, h("div", { class: "card-head" }, h("h3", { text: "Pieces" })), parts) : null,
      isTerritory(f) ? h("section", { class: "card" }, h("div", { class: "card-head" }, h("h3", { text: "SLAI Spatial Agent" }), h("button", { class: "textbtn", type: "button", text: "About", on: { click: () => this.host.openAgent() } })), near) : null);
    if (isTerritory(f)) this.load(id, parts, near);
  }

  private load(id: number, parts: HTMLElement, near: HTMLElement): void {
    const token = this.token;
    void api.parts(id).then((r) => { if (token === this.token) this.parts(r, parts); }, (error) => { if (token === this.token) replace(parts, h("p", { class: "muted", text: messageOf(error) })); });
    const reach = this.host.nearbyDegrees();
    void Promise.all([api.connected(id), api.nearby(id, reach)]).then(([c, n]) => { if (token === this.token) this.agent(near, c, n, reach); },
      (error) => { if (token === this.token) replace(near, h("div", { class: "notice err" }, glyph("alert"), h("span", { class: "grow", text: messageOf(error) }))); });
  }

  private parts(r: PartsReply, into: HTMLElement): void {
    const m = this.host.model;
    replace(into,
      h("p", { class: "muted", text: `${plural(r.parts.length, "separate piece")}${r.landmasses.length ? ` on ${plural(r.landmasses.length, "island or continent", "islands and continents")}` : ""}.` }),
      h("ul", { class: "plain" }, r.parts.slice(0, 8).map((p) => h("li", {}, h("button", { class: "textbtn", type: "button", text: `${p.cells.toLocaleString()} cells · ${lonLat(p.centroid)}`, on: { click: () => this.host.focusOn(p.centroid) } })))),
      r.landmasses.length ? h("p", { class: "muted", text: r.landmasses.slice(0, 6).map((l) => m.landmassName(l.id)).join(", ") + (r.landmasses.length > 6 ? "…" : "") }) : null);
  }

  private agent(into: HTMLElement, c: ConnectedReply, n: NearbyReply, reach: number): void {
    const link = (id: number, name: string): HTMLElement => h("button", { class: "textbtn", type: "button", text: name, on: { click: () => this.host.select(id) } });
    const list = (items: HTMLElement[]): HTMLElement => (items.length ? h("p", { class: "chiprow" }, items.flatMap((x, i) => [i ? ", " : "", x])) : h("p", { class: "muted", text: "None." }));
    replace(into,
      h("span", { class: "label", text: "Shares a border with" }), list(c.borders.map((b) => link(b.id, b.name))),
      h("span", { class: "label", text: `Within ${reach}° of its centre` }), list(n.territories.map((t) => link(t.id, `${t.name} (${t.angle.toFixed(1)}°)`))),
      h("p", { class: "muted small", text: c.note }));
  }
}

export const lonLat = ([lon, lat]: LonLat): string => `${Math.abs(lat).toFixed(1)}°${lat >= 0 ? "N" : "S"} ${Math.abs(lon).toFixed(1)}°${lon >= 0 ? "E" : "W"}`;

export async function renameDialog(current: string): Promise<string | null> {
  return promptDialog({ title: "Rename", label: "Name", value: current, maxLength: 100, confirmLabel: "Save" });
}
