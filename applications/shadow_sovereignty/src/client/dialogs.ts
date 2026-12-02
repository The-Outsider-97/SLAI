/** The dialogs: settings (appearance, how the map is drawn, data), the SLAI Spatial Agent, and the history of changes. */
import { h, labelled, replace } from "../../../tools/web/src/dom.js";
import { glyph } from "../../../tools/web/src/icons.js";
import { appearanceControls, type Appearance } from "../../../tools/web/src/theme.js";
import { openDialog, saveBlob, toast } from "../../../tools/web/src/ui.js";
import { formatBytes, plural } from "../../../tools/web/src/util.js";
import { api } from "./api.js";
import { messageOf } from "./editor.js";
import type { WorldModel } from "./model.js";
import type { AgentReply, Analysis, Bootstrap, HistoryReply, Prefs } from "./types.js";

export interface SettingsHost {
  prefs(): Prefs;
  save(patch: Partial<Prefs>): Promise<void>;
  boot: Bootstrap;
  importProject(project: unknown): Promise<void>;
  importNames(names: Record<string, string>): Promise<void>;
}

const select = <T extends string>(options: ReadonlyArray<[T, string]>, value: T, change: (v: T) => void): HTMLSelectElement => {
  const el = h("select", { on: { change: () => change(el.value as T) } }, options.map(([v, label]) => h("option", { value: v, text: label })));
  el.value = value;
  return el;
};
const toggle = (label: string, checked: boolean, change: (v: boolean) => void): HTMLElement =>
  h("label", { class: "switch" }, h("input", { type: "checkbox", checked, on: { change: (ev) => change((ev.target as HTMLInputElement).checked) } }), h("span", { text: label }));

export function settingsDialog(host: SettingsHost): void {
  const p = host.prefs();
  const appearance: Appearance = { theme: p.theme, scale: p.scale, motion: p.motion };
  const opacity = h("input", { type: "range", min: "0.2", max: "1", step: "0.05", value: String(p.opacity), attrs: { "aria-label": "Colour strength" }, on: { change: () => void host.save({ opacity: Number(opacity.value) }) } });
  const reach = h("input", { type: "number", min: "1", max: "90", step: "1", value: String(p.nearby_degrees), on: { change: () => void host.save({ nearby_degrees: Math.min(90, Math.max(1, Number(reach.value) || 20)) }) } });
  const backups = h("p", { class: "muted" });
  const showBackups = (): void => { void api.backups().then((list) => { backups.textContent = list.length ? `${plural(list.length, "backup")}, newest ${list[0]?.name} (${formatBytes(list[0]?.bytes ?? 0)}).` : "No backups yet."; }, () => undefined); };
  showBackups();
  const file = h("input", { type: "file", accept: "application/json,.json", hidden: true, on: { change: () => void readFile() } });
  const readFile = async (): Promise<void> => {
    const chosen = file.files?.[0];
    file.value = "";
    if (!chosen) return;
    try {
      const data: unknown = JSON.parse(await chosen.text());
      handle.close();
      if (data && typeof data === "object" && "names" in data && Object.keys(data).length === 1) await host.importNames((data as { names: Record<string, string> }).names);
      else await host.importProject(data);
    } catch (error) { toast(messageOf(error instanceof SyntaxError ? new Error("That file is not valid JSON.") : error), { kind: "error" }); }
  };
  const body = h("div", { class: "settings" },
    h("section", {}, h("h3", { text: "Appearance" }), appearanceControls(appearance, (next) => void host.save({ theme: next.theme, scale: next.scale, motion: next.motion }))),
    h("section", {}, h("h3", { text: "The map" }),
      h("div", { class: "fields" },
        labelled("Political display", select<Prefs["map"]>([["auto", "Automatic"], ["original", "Original picture only"], ["borders", "Atlas borders on the picture"], ["colours", "Every territory in colour"]], p.map, (map) => void host.save({ map })),
          { hint: "Automatic shows the original picture until you make a territorial change, then colours." }),
        labelled("Surface", select<Prefs["texture"]>([["albedo", "Satellite colour"], ["physical", "Physical atlas"], ["height", "Elevation"], ["normal", "Relief"]], p.texture, (texture) => void host.save({ texture }))),
        labelled("Picture quality", select<Prefs["quality"]>([["auto", "Automatic"], ["1024", "Low (1K)"], ["2048", "Medium (2K)"], ["4096", "High (4K)"]], p.quality, (quality) => void host.save({ quality }))),
        labelled("Colour strength", opacity)),
      h("div", { class: "stack" },
        toggle("Borders", p.borders, (borders) => void host.save({ borders })), toggle("Names", p.labels, (labels) => void host.save({ labels })),
        toggle("Island and continent names", p.islands, (islands) => void host.save({ islands })), toggle("Rivers, lakes, cities and other drawn features", p.rivers, (rivers) => void host.save({ rivers })),
        toggle("Turn the globe slowly", p.rotate, (rotate) => void host.save({ rotate })))),
    h("section", {}, h("h3", { text: "Editing" }),
      toggle("Ask before restoring something to its original", p.confirm_reset, (confirm_reset) => void host.save({ confirm_reset })),
      labelled("“Nearby” distance (degrees)", reach, { hint: "Used when the SLAI Spatial Agent lists the territories around a place." })),
    h("section", {}, h("h3", { text: "Your data" }),
      h("p", { class: "muted", text: `Saved automatically in ${host.boot.storage.dataDir}. Every change can be undone, and the history survives restarting.` }), backups,
      h("div", { class: "row" },
        h("button", { class: "btn", type: "button", on: { click: () => void api.backup().then((r) => { toast(`Backup saved: ${r.name}`, { kind: "ok" }); showBackups(); }, (e) => toast(messageOf(e), { kind: "error" })) } }, glyph("save"), "Back up now"),
        h("button", { class: "btn", type: "button", on: { click: () => void api.exportProject().then(({ blob, filename }) => saveBlob(blob, filename), (e) => toast(messageOf(e), { kind: "error" })) } }, glyph("download"), "Export project"),
        h("button", { class: "btn", type: "button", on: { click: () => file.click() } }, glyph("upload"), "Import…"), file)));
  const handle = openDialog({ title: "Settings", size: "wide", body, noCancel: true, actions: [{ label: "Close", kind: "primary", run: () => null }] });
}

// ----------------------------------------------------------------------------------------------------------------------------------------- the agent
export function agentDialog(model: WorldModel, selected: () => number[]): void {
  const body = h("div", { class: "agent-dialog" }, h("p", { class: "muted", text: "Loading…" }));
  openDialog({ title: "SLAI Spatial Agent", size: "wide", body, noCancel: true, actions: [{ label: "Close", kind: "primary", run: () => null }] });
  const analysis = h("div", {});
  const load = async (): Promise<void> => {
    try { render(await api.agent()); } catch (error) { replace(body, h("div", { class: "notice err" }, glyph("alert"), h("span", { class: "grow", text: messageOf(error) }))); }
  };
  const run = async (): Promise<void> => {
    const ids = selected().filter((id) => model.stats.has(id));
    if (ids.length < 2) return void replace(analysis, h("p", { class: "muted", text: "Select two or more territories (in Edit, or with Shift-click in the list) to compare them." }));
    replace(analysis, h("p", { class: "muted", text: "Asking the agent…" }));
    try { replace(analysis, analysisView(model, await api.analyse(ids))); } catch (error) { replace(analysis, h("p", { class: "notice err", text: messageOf(error) })); }
  };
  const render = (a: AgentReply): void => {
    replace(body,
      h("div", { class: `notice ${a.available ? "ok" : "err"}` }, glyph(a.available ? "check" : "alert"), h("span", { class: "grow", text: a.available ? `${a.label} is connected.` : `${a.label} is not available: ${a.reason ?? "unknown reason"}` })),
      h("p", { text: a.purpose }),
      a.operations?.length ? h("p", { class: "muted", text: `Operations used: ${a.operations.join(", ")}.` }) : null,
      h("h3", { text: "Calls so far" }),
      a.health.operations.length ? h("table", { class: "grid" }, h("thead", {}, h("tr", {}, ["Operation", "Calls", "Failures", "Mean ms", "p95 ms"].map((t) => h("th", { text: t })))),
        h("tbody", {}, a.health.operations.map((o) => h("tr", {}, h("td", { text: o.operation }), h("td", { text: String(o.calls) }), h("td", { text: String(o.failures) }), h("td", { text: o.mean_ms?.toFixed(1) ?? "–" }), h("td", { text: o.p95_ms?.toFixed(1) ?? "–" }))))) : h("p", { class: "muted", text: "None yet." }),
      h("p", { class: "muted small", text: a.health.basis }),
      h("h3", { text: "Compare the selected territories" }),
      h("div", { class: "row" }, h("button", { class: "btn", type: "button", on: { click: () => void run() } }, glyph("search"), "Ask the agent")), analysis);
  };
  void load();
}

function analysisView(model: WorldModel, a: Analysis): HTMLElement {
  const relation = (p: Analysis["pairs"][number]): string => p.relations.join(", ") || (p.boxesCollide ? "boxes collide" : `${p.boxGapAngle.toFixed(1)}° apart`);
  const rows = a.pairs.map((p) => h("tr", {}, h("td", { text: `${model.name(p.a)} – ${model.name(p.b)}` }), h("td", { text: `${p.centreAngle.toFixed(1)}°` }), h("td", { text: p.borderShared ? "yes" : "no" }), h("td", { text: relation(p) })));
  return h("div", {},
    h("p", { text: a.connected ? "These territories form one connected group." : "These territories are not all connected by shared borders." }),
    h("table", { class: "grid" }, h("thead", {}, h("tr", {}, ["Pair", "Centres", "Border", "Agent's box relation"].map((t) => h("th", { text: t })))), h("tbody", {}, rows)),
    h("p", { class: "muted small", text: a.note }));
}

// ----------------------------------------------------------------------------------------------------------------------------------------- history
export function historyDialog(): void {
  const body = h("div", {}, h("p", { class: "muted", text: "Loading…" }));
  openDialog({ title: "History", body, noCancel: true, actions: [{ label: "Close", kind: "primary", run: () => null }] });
  void api.history().then((r: HistoryReply) => {
    replace(body,
      r.steps.length ? h("ol", { class: "history" }, r.steps.map((s, i) => h("li", { class: i >= r.cursor ? "undone" : "" }, h("span", { class: "grow", text: s.label }), h("span", { class: "muted", text: `${s.cells.toLocaleString()} cells` })))) : h("p", { class: "empty", text: "Nothing has been changed yet." }),
      h("p", { class: "muted small", text: r.steps.some((_, i) => i >= r.cursor) ? "Greyed entries were undone and can be redone." : "Undo and Redo are in the top bar (Ctrl+Z, Ctrl+Y)." }));
  }, (error) => replace(body, h("p", { class: "notice err", text: messageOf(error) })));
}
