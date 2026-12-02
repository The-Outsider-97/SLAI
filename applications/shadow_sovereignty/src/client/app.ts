/** The application shell: top bar, explorer, map, side panel (details while browsing, the Edit panel while editing) and status line. It wires the pieces
 *  together and owns the rules about entering and leaving Edit; the pieces themselves know nothing about each other. */
import { $, h } from "../../../tools/web/src/dom.js";
import { glyph } from "../../../tools/web/src/icons.js";
import { applyAppearance } from "../../../tools/web/src/theme.js";
import { confirmDialog, toast } from "../../../tools/web/src/ui.js";
import { api } from "./api.js";
import { agentDialog, historyDialog, settingsDialog } from "./dialogs.js";
import { Details, lonLat, renameDialog } from "./details.js";
import { Editor, messageOf, type Layer } from "./editor.js";
import { EditPanel } from "./editpanel.js";
import { Explorer, type Group } from "./explorer.js";
import { WorldModel } from "./model.js";
import { Scene, type Mode } from "./scene.js";
import type { Bootstrap, LonLat, Prefs } from "./types.js";

const typing = (target: EventTarget | null): boolean => target instanceof HTMLElement && (target.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName));

export class App {
  readonly el: HTMLElement;
  private prefs: Prefs;
  private readonly editor: Editor;
  private readonly scene: Scene;
  private readonly explorer: Explorer;
  private readonly details: Details;
  private readonly editPanel: EditPanel;
  private readonly side = h("aside", { class: "side", attrs: { "aria-label": "Details" } });
  private readonly caption = h("span", { class: "caption" });
  private readonly banner = h("div", { class: "edit-banner", hidden: true });
  private readonly undoButton = h("button", { class: "iconbtn", type: "button", attrs: { "aria-label": "Undo (Ctrl+Z)", title: "Undo (Ctrl+Z)" }, on: { click: () => void this.editor.undo() } }, glyph("undo"));
  private readonly redoButton = h("button", { class: "iconbtn", type: "button", attrs: { "aria-label": "Redo (Ctrl+Y)", title: "Redo (Ctrl+Y)" }, on: { click: () => void this.editor.redo() } }, glyph("repeat"));
  private readonly editButton = h("button", { class: "btn", type: "button", attrs: { "aria-pressed": "false" }, on: { click: () => void this.toggleEdit() } });
  private readonly viewButtons = new Map<Mode, HTMLButtonElement>();
  private readonly revision = h("span", { class: "muted" });
  private readonly agentChip = h("button", { class: "chip", type: "button", on: { click: () => agentDialog(this.model, () => this.selectedIds()) } });
  private explorerKey = "";
  private seenVersion = -1;
  private wasEditing = false;

  constructor(private readonly boot: Bootstrap, private readonly model: WorldModel) {
    this.prefs = boot.prefs;
    this.editor = new Editor(model, api, () => this.scene.view.degreesPerPixel());
    this.scene = new Scene(model, this.editor, this.prefs);
    this.explorer = new Explorer({ model, editor: this.editor, browsing: () => this.scene.browse, pick: (group, id) => this.pickFromList(group, id) });
    this.details = new Details({
      model, nearbyDegrees: () => this.prefs.nearby_degrees, focusOn: (at) => this.scene.focus(at), editThis: (kind, id) => this.enterEdit(kind === "island" ? "islands" : "country", id),
      rename: (id) => this.rename(id), select: (id) => this.browseSelect(id), openAgent: () => agentDialog(model, () => this.selectedIds()),
    });
    this.editPanel = new EditPanel({ model, editor: this.editor, prefs: () => this.prefs, done: () => this.leaveEdit() });
    this.el = this.layout();
    this.scene.setHooks({
      ...this.editor.hooks(),
      click: (at, ev) => { if (this.editor.active) this.editor.hooks().click?.(at, ev); else this.browseClick(at); },
      hover: (at) => { this.caption.textContent = at ? `${lonLat(at)} · ${this.under(at)}` : "Drag to turn the globe · scroll to zoom · click to select"; },
      doubleClick: (at) => { if (at && !this.editor.active) this.scene.focus(at, 1.6); },
    });
    this.editor.onChange(() => this.refresh());
    document.addEventListener("keydown", (ev) => this.key(ev));
    document.addEventListener("keyup", (ev) => { if (ev.key === " " && this.editor.navigating && !typing(ev.target)) this.editor.navigating = false; });
    applyAppearance({ theme: this.prefs.theme, scale: this.prefs.scale, motion: this.prefs.motion }, "raised");
    this.scene.onProblem = (message) => toast(message, { kind: "error" });
    this.side.replaceChildren(this.details.el);
    this.scene.setPrefs(this.prefs);
    this.refresh();
    if (this.scene.globeProblem) toast(`The 3D globe is not available (${this.scene.globeProblem}). The flat atlas shows the same world.`, { kind: "info", timeoutMs: 12000 });
    if (boot.restored) toast(boot.restored, { kind: "info" });
    if (boot.recovered) toast(boot.recovered, { kind: "error", timeoutMs: 0 });
  }

  /** Settles when the map pictures have loaded, so that the start-up screen can stay until the atlas shows something. */
  get pictures(): Promise<void> { return this.scene.pictures; }

  // ------------------------------------------------------------------------------------------------------------------------------- layout
  private layout(): HTMLElement {
    const view = (mode: Mode, label: string): HTMLButtonElement => {
      const b = h("button", { type: "button", attrs: { "aria-pressed": String(this.scene.mode === mode) }, disabled: mode === "globe" && !this.scene.globe, on: { click: () => this.setMode(mode) } }, label);
      this.viewButtons.set(mode, b);
      return b;
    };
    const top = h("header", { class: "topbar" },
      h("button", { class: "iconbtn menu", type: "button", attrs: { "aria-label": "Show or hide the list of places" }, on: { click: () => this.el.classList.toggle("explorer-open") } }, glyph("menu")),
      h("a", { class: "brand", href: "/" }, h("img", { src: "/assets/logo.png", alt: "", width: "28", height: "28" }), h("span", {}, h("strong", { text: "Shadow Sovereignty" }), h("small", { text: "The planetary atlas" }))),
      h("div", { class: "grow" }),
      h("div", { class: "seg", attrs: { role: "group", "aria-label": "View" } }, view("globe", "Globe"), view("flat", "Atlas")),
      h("div", { class: "row tight" }, this.undoButton, this.redoButton, h("button", { class: "iconbtn", type: "button", attrs: { "aria-label": "History", title: "History" }, on: { click: () => historyDialog() } }, glyph("clock"))),
      this.editButton,
      h("button", { class: "iconbtn", type: "button", attrs: { "aria-label": "Settings", title: "Settings" }, on: { click: () => this.settings() } }, glyph("settings")));

    const zoom = h("div", { class: "zoom", attrs: { role: "group", "aria-label": "Zoom" } },
      h("button", { class: "iconbtn", type: "button", attrs: { "aria-label": "Zoom in" }, on: { click: () => this.scene.zoom(1.5) } }, glyph("plus")),
      h("button", { class: "iconbtn", type: "button", attrs: { "aria-label": "Zoom out" }, on: { click: () => this.scene.zoom(1 / 1.5) } }, glyph("minus")),
      h("button", { class: "iconbtn", type: "button", attrs: { "aria-label": "Reset the view" }, on: { click: () => this.scene.home() } }, glyph("home")));
    const stage = h("section", { class: "stage", attrs: { "aria-label": "The map" } }, this.scene.host, this.banner, zoom, h("div", { class: "statusline" }, this.caption));
    const bottom = h("footer", { class: "bottombar" }, this.agentChip, h("div", { class: "grow" }), this.revision);
    return h("div", { class: "app", data: { editing: "false" } }, top, h("aside", { class: "explorer-pane", attrs: { "aria-label": "Places" } }, this.explorer.el), stage, this.side, bottom);
  }

  private setMode(mode: Mode): void {
    this.scene.show(mode);
    for (const [m, b] of this.viewButtons) b.setAttribute("aria-pressed", String(this.scene.mode === m));
  }

  // ------------------------------------------------------------------------------------------------------------------------------- edit mode
  private async toggleEdit(): Promise<void> { if (this.editor.active) await this.leaveEdit(); else this.enterEdit("country"); }

  /** Enter Edit (or stay in it), optionally with a layer and an item already selected. */
  private enterEdit(layer: Layer, id?: number): void {
    const e = this.editor;
    if (!e.active) e.enter();
    if (e.layer !== layer) e.setLayer(layer);
    this.scene.browse.clear();
    if (id !== undefined) { if (layer === "islands") e.landmasses.add(id); else e.selected.add(id); }
    e.say(id !== undefined ? "Ready. Choose what to do with it below." : "Pick territories on the map, or use the tools below.");
  }

  /** Leave Edit. Asks first only when an unfinished drawing, a chosen part or a reviewed-but-unapplied change would be lost. */
  private async leaveEdit(): Promise<void> {
    if (!this.editor.active) return;
    if (this.editor.unsaved() && !(await confirmDialog({ title: "Leave Edit?", message: "You have a change that has not been applied.", detail: "Leaving drops it. Everything you already applied is saved.", confirmLabel: "Leave and discard", danger: true }))) return;
    this.editor.exit();
  }

  private key(ev: KeyboardEvent): void {
    if (document.querySelector("dialog[open]")) return;
    const e = this.editor, mod = ev.ctrlKey || ev.metaKey;
    if (ev.key === "Escape" && e.active) { ev.preventDefault(); if (typing(ev.target)) (ev.target as HTMLElement).blur(); else e.back(); return; }
    if (typing(ev.target)) return;
    if (mod && ev.key.toLowerCase() === "z") { ev.preventDefault(); void (ev.shiftKey ? e.redo() : e.undo()); }
    else if (mod && ev.key.toLowerCase() === "y") { ev.preventDefault(); void e.redo(); }
    else if (e.active && ev.key === " " && e.drawing()) { ev.preventDefault(); e.navigating = true; }
    else if (e.active && ev.key === "Enter" && e.pending) { ev.preventDefault(); void e.confirm(); }
    else if (e.active && ev.key === "Backspace" && e.draft.length) { ev.preventDefault(); e.draft.pop(); e.say(""); }
  }

  // ------------------------------------------------------------------------------------------------------------------------------- browsing
  private under(at: LonLat): string {
    const m = this.model, id = m.ownerAt(at[0], at[1]), land = m.landmassAt(at[0], at[1]);
    return [m.isActive(id) ? m.name(id) : "", land ? m.landmassName(land) : ""].filter(Boolean).join(" · ") || "open water";
  }

  private browseClick(at: LonLat | null): void {
    if (!at) return this.browseSelect(null);
    const id = this.model.ownerAt(at[0], at[1]);
    this.browseSelect(this.model.isActive(id) ? id : null);
  }

  private browseSelect(id: number | null): void {
    this.scene.browse.clear();
    if (id !== null) this.scene.browse.add(id);
    this.details.show(id === null ? null : { kind: "territory", id });
    this.refresh();
  }

  private pickFromList(group: Group, id: number): void {
    const m = this.model, e = this.editor;
    const layer: Layer = group === "country" ? "country" : group === "ocean" ? "ocean" : group === "islands" ? "islands" : (m.feature(id)?.type ?? "country");
    if (e.active) {
      if (e.layer !== layer) e.setLayer(layer);
      e.toggle(id, true);
      this.scene.focus(group === "islands" ? m.landmasses.find((l) => l.id === id)?.anchor ?? null : m.centroid(id));
      return;
    }
    if (group === "islands") {
      this.scene.browse.clear();
      this.details.show({ kind: "island", id });
      this.scene.focus(m.landmasses.find((l) => l.id === id)?.anchor ?? null);
      this.refresh();
    } else {
      this.browseSelect(id);
      this.scene.focus(m.centroid(id));
    }
  }

  private async rename(id: number): Promise<void> {
    const name = await renameDialog(this.model.feature(id)?.name ?? "");
    if (name !== null) await this.editor.setProperties(id, { name });
  }

  private selectedIds(): number[] { return this.editor.active ? [...this.editor.selected] : [...this.scene.browse]; }

  // ------------------------------------------------------------------------------------------------------------------------------- settings
  private settings(): void {
    settingsDialog({
      prefs: () => this.prefs, boot: this.boot,
      save: async (patch) => {
        try {
          this.prefs = await api.savePrefs(patch);
          applyAppearance({ theme: this.prefs.theme, scale: this.prefs.scale, motion: this.prefs.motion }, "raised");
          this.scene.setPrefs(this.prefs);
          this.refresh();
        } catch (error) { toast(messageOf(error), { kind: "error" }); }
      },
      importProject: async (project) => { this.enterEdit("country"); await this.editor.importProject(project); },
      importNames: async (names) => { this.enterEdit("country"); await this.editor.importNames(names); },
    });
  }

  // ------------------------------------------------------------------------------------------------------------------------------- keeping everything current
  private refresh(): void {
    const e = this.editor, m = this.model;
    const editing = e.active;
    if (editing !== this.wasEditing) {
      this.wasEditing = editing;
      this.side.replaceChildren(editing ? this.editPanel.el : this.details.el);
      this.el.dataset["editing"] = String(editing);
      this.scene.setPrefs(this.prefs);                                              // the spin stops while editing, and "automatic" map style follows Edit
      this.banner.hidden = !editing;
      if (editing) this.banner.replaceChildren(glyph("edit"), h("span", { text: "Edit mode" }), h("span", { class: "muted", text: "Esc steps back · Done leaves" }), h("button", { class: "btn small", type: "button", text: "Done", on: { click: () => void this.leaveEdit() } }));
    }
    this.editButton.setAttribute("aria-pressed", String(editing));
    this.editButton.replaceChildren(glyph(editing ? "check" : "edit"), editing ? "Done" : "Edit");
    this.editButton.classList.toggle("primary", editing);
    this.undoButton.disabled = e.busy || !m.summary.canUndo;
    this.redoButton.disabled = e.busy || !m.summary.canRedo;
    this.undoButton.title = m.summary.undoLabel ? `Undo: ${m.summary.undoLabel} (Ctrl+Z)` : "Undo (Ctrl+Z)";
    this.redoButton.title = m.summary.redoLabel ? `Redo: ${m.summary.redoLabel} (Ctrl+Y)` : "Redo (Ctrl+Y)";
    for (const id of [...this.scene.browse]) if (!m.isActive(id)) { this.scene.browse.delete(id); this.details.show(null); }

    const key = `${m.version}|${editing ? [...e.selected, "L", ...e.landmasses, e.layer].join(",") : [...this.scene.browse].join(",")}|${this.explorer.group}`;
    if (key !== this.explorerKey) { this.explorerKey = key; this.explorer.sync(); }
    if (m.version !== this.seenVersion) { this.seenVersion = m.version; this.details.refresh(); }
    this.agentChip.replaceChildren(glyph(this.boot.agent.available ? "check" : "alert"), `SLAI ${this.boot.agent.label}`);
    this.agentChip.classList.toggle("bad", !this.boot.agent.available);
    this.revision.textContent = `Revision ${m.summary.revision}${m.summary.historyLength ? ` · ${m.summary.historyLength} change${m.summary.historyLength === 1 ? "" : "s"} saved` : ""}`;
    this.scene.requestPaint();
  }
}

export function mount(boot: Bootstrap, model: WorldModel): App {
  const app = new App(boot, model);
  $("#root").replaceChildren(app.el);
  return app;
}
