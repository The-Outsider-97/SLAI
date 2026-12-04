/** The Edit panel. It is built once and brought up to date by ``sync()`` whenever the editor or the world changes, so text being typed is never lost.
 *  Everything it offers is a thin form over one ``Editor`` method; the rules (what may be united, what an outline must satisfy) live on the server, and
 *  the SLAI Spatial Agent has the last word on every drawn outline. */
import { h, labelled, replace } from "../../../tools/web/src/dom.js";
import { glyph } from "../../../tools/web/src/icons.js";
import { confirmDialog } from "../../../tools/web/src/ui.js";
import { plural } from "../../../tools/web/src/util.js";
import { isVectorLayer, type Editor, type Layer, type Tool } from "./editor.js";
import type { WorldModel } from "./model.js";
import type { Prefs, VectorType } from "./types.js";

export const LAYERS: ReadonlyArray<{ layer: Layer; label: string; glyph: string }> = [
  { layer: "country", label: "Countries", glyph: "flag" },
  { layer: "ocean", label: "Oceans", glyph: "moon" },
  { layer: "islands", label: "Islands", glyph: "pin" },
  { layer: "river", label: "Rivers", glyph: "link" },
  { layer: "lake", label: "Lakes", glyph: "database" },
  { layer: "city", label: "Cities", glyph: "home" },
  { layer: "town", label: "Towns", glyph: "tag" },
  { layer: "tribal", label: "Tribal", glyph: "user" },
];

const SELECT_TOOLS: ReadonlyArray<{ tool: Tool; label: string; hint: string }> = [
  { tool: "pick", label: "Click", hint: "Click to select, click again to deselect." },
  { tool: "lasso", label: "Lasso", hint: "Drag a free outline around what you want." },
  { tool: "box", label: "Box", hint: "Drag a rectangle around what you want." },
];

export interface EditPanelHost {
  model: WorldModel;
  editor: Editor;
  prefs(): Prefs;
  /** Leave Edit (after asking, when something would be lost). */
  done(): Promise<void>;
}

interface Card { el: HTMLElement; show: () => boolean; refresh?: () => void }

export class EditPanel {
  readonly el: HTMLElement;
  private readonly e: Editor;
  private readonly m: WorldModel;
  private readonly cards: Card[] = [];
  private readonly layerButtons = new Map<Layer, HTMLButtonElement>();
  private readonly toolButtons = new Map<Tool, HTMLButtonElement>();
  private readonly status = h("p", { class: "edit-status", attrs: { role: "status" } });
  private readonly chips = h("div", { class: "chips edit-selection" });
  private readonly selectionTitle = h("span", { class: "label" });
  private readonly previewBox = h("section", { class: "card preview", hidden: true });
  private readonly selectTools = h("div", { class: "seg", attrs: { role: "group", "aria-label": "Selection tool" } });
  private optionsKey = "";

  // persistent fields
  private readonly uniteName = h("input", { type: "text", placeholder: "Keep the first name, or type a new one", attrs: { maxlength: 100, autocomplete: "off" } });
  private readonly uniteKeep = h("select", {});
  private readonly assignTarget = h("select", {});
  private readonly assignName = h("input", { type: "text", placeholder: "Name of the new country", attrs: { maxlength: 100, autocomplete: "off" } });
  private readonly detachName = h("input", { type: "text", placeholder: "Name of the new country (optional)", attrs: { maxlength: 100, autocomplete: "off" } });
  private readonly detachTarget = h("select", {});
  private readonly splitName = h("input", { type: "text", placeholder: "Name of the new country (optional)", attrs: { maxlength: 100, autocomplete: "off" } });
  private readonly regionName = h("input", { type: "text", placeholder: "Name of the new ocean region", attrs: { maxlength: 100, autocomplete: "off" } });
  private readonly drawName = h("input", { type: "text", placeholder: "Name (optional)", attrs: { maxlength: 100, autocomplete: "off" } });
  private readonly drawCoastal = h("input", { type: "checkbox" });
  private readonly propName = h("input", { type: "text", attrs: { maxlength: 100, autocomplete: "off" } });
  private readonly propText = h("textarea", { attrs: { rows: 3, maxlength: 4000 } });
  private readonly propColour = h("input", { type: "color", value: "#888888" });
  private readonly propUseColour = h("input", { type: "checkbox" });
  private readonly propVisible = h("input", { type: "checkbox" });
  private readonly propLabels = h("input", { type: "checkbox" });
  private propFor = -1;

  constructor(private readonly host: EditPanelHost) {
    this.e = host.editor;
    this.m = host.model;
    this.el = h("div", { class: "edit-panel" });
    this.build();
    this.e.onChange(() => this.sync());
    this.sync();
  }

  // ------------------------------------------------------------------------------------------------------------------------------- structure
  private build(): void {
    const e = this.e;
    const done = h("button", { class: "btn primary", type: "button", attrs: { "aria-label": "Done editing (Esc)" }, on: { click: () => void this.host.done() } }, glyph("check"), "Done");
    const head = h("header", { class: "edit-head" }, h("div", {}, h("span", { class: "eyebrow", text: "Edit mode" }), h("h2", { text: "Editing the world" })), done);

    const layers = h("div", { class: "chips", attrs: { role: "group", "aria-label": "What to edit" } }, LAYERS.map(({ layer, label, glyph: g }) => {
      const b = h("button", { class: "chip", type: "button", attrs: { "aria-pressed": "false" }, on: { click: () => e.setLayer(layer) } }, glyph(g), label);
      this.layerButtons.set(layer, b);
      return b;
    }));

    for (const { tool, label, hint } of SELECT_TOOLS) {
      const b = h("button", { type: "button", attrs: { title: hint, "aria-pressed": "false" }, on: { click: () => e.setTool(tool) } }, label);
      this.toolButtons.set(tool, b);
      this.selectTools.appendChild(b);
    }
    const mode = h("select", { attrs: { "aria-label": "Lasso and box select" }, on: { change: () => { e.selectMode = mode.value === "touch" ? "touch" : "inside"; } } },
      h("option", { value: "inside", text: "Mostly inside the outline" }), h("option", { value: "touch", text: "Anything the outline touches" }));
    const navigate = h("button", { class: "btn small", type: "button", attrs: { "aria-pressed": "false", title: "Drag to move the view while a drawing tool is active (or hold Space)" },
      on: { click: () => { e.navigating = !e.navigating; navigate.setAttribute("aria-pressed", String(e.navigating)); } } }, glyph("drag"), "Move view");
    const snap = h("label", { class: "switch" }, h("input", { type: "checkbox", checked: e.snap, on: { change: (ev) => { e.snap = (ev.target as HTMLInputElement).checked; } } }), h("span", { text: "Snap to borders" }));
    const free = h("label", { class: "switch" }, h("input", { type: "checkbox", checked: e.freehand, on: { change: (ev) => { e.freehand = (ev.target as HTMLInputElement).checked; } } }), h("span", { text: "Freehand drawing" }));

    const select = h("section", { class: "card" },
      h("div", { class: "card-head" }, h("h3", { text: "Select" }), this.selectionTitle),
      this.selectTools,
      h("div", { class: "field" }, mode),
      this.chips,
      h("div", { class: "row" }, h("button", { class: "btn small", type: "button", text: "Clear selection", on: { click: () => e.clearSelection() } }), navigate),
      h("div", { class: "row" }, snap, free),
    );

    this.el.append(head, h("section", { class: "card" }, h("div", { class: "card-head" }, h("h3", { text: "What do you want to edit?" })), layers), select, this.status);

    this.addCards();
    this.el.append(this.previewBox);
  }

  private card(title: string, help: string, body: Array<HTMLElement | null>, show: () => boolean, refresh?: () => void): HTMLElement {
    const el = h("section", { class: "card action", hidden: true }, h("div", { class: "card-head" }, h("h3", { text: title })), help ? h("p", { class: "muted", text: help }) : null, ...body);
    this.cards.push({ el, show, ...(refresh ? { refresh } : {}) });
    this.el.appendChild(el);
    return el;
  }

  private button(label: string, run: () => void, options: { primary?: boolean; icon?: string; danger?: boolean; enabled?: () => boolean } = {}): HTMLButtonElement {
    const b = h("button", { class: `btn${options.primary ? " primary" : ""}${options.danger ? " danger" : ""}`, type: "button", on: { click: run } }, options.icon ? glyph(options.icon) : null, label);
    if (options.enabled) this.enable.push(() => { b.disabled = this.e.busy || !options.enabled!(); });
    else this.enable.push(() => { b.disabled = this.e.busy; });
    return b;
  }
  private readonly enable: Array<() => void> = [];

  private addCards(): void {
    const e = this.e;
    const territory = (): boolean => e.layer === "country" || e.layer === "ocean";

    // --- unite
    this.card("Unite", "Make several territories one. They do not have to touch: islands and distant lands can share one country. Each keeps its own island name.",
      [labelled("Name", this.uniteName), labelled("Absorb into", this.uniteKeep, { hint: "Choose an existing one to keep its name and colour, or make a new one." }),
        h("div", { class: "row" }, this.button("Preview unite", () => void e.unite(this.uniteName.value.trim(), this.uniteKeep.value ? Number(this.uniteKeep.value) : null), { primary: true, icon: "link", enabled: () => e.selected.size >= 2 }))],
      () => territory());

    // --- assign islands
    this.card("Assign islands", "Give the chosen islands and continents to a country, whatever they are owned by now. Nothing has to be adjacent.",
      [labelled("Give them to", this.assignTarget), labelled("New country name", this.assignName),
        h("div", { class: "row" }, this.button("Preview assign", () => void e.assign(this.assignTarget.value ? Number(this.assignTarget.value) : null, this.assignName.value.trim()), { primary: true, icon: "pin", enabled: () => e.landmasses.size >= 1 }))],
      () => e.layer === "islands");

    // --- detach
    this.card("Detach pieces", "Take islands or exclaves out of one country and give them to a new or another country.",
      [h("div", { class: "row" }, this.button("Choose pieces on the map", () => e.setTool("parts"), { icon: "layout", enabled: () => e.selected.size === 1 })),
        labelled("New country name", this.detachName), labelled("Or give them to", this.detachTarget),
        h("div", { class: "row" }, this.button("Preview detach", () => void e.detach(this.detachName.value.trim(), this.detachTarget.value ? Number(this.detachTarget.value) : null), { primary: true, enabled: () => e.partCells.length > 0 }))],
      () => e.layer === "country");

    // --- split
    this.card("Split a country", "Draw a cut across one country; the part on the new side becomes a country of its own.",
      [h("div", { class: "row" }, this.button("Draw the cut", () => e.setTool("split"), { icon: "edit", enabled: () => e.selected.size === 1 })), labelled("New country name", this.splitName),
        h("div", { class: "row" }, this.button("Preview split", () => void e.split(this.splitName.value.trim()), { primary: true, enabled: () => e.tool === "split" && e.draft.length >= 2 }))],
      () => e.layer === "country");

    // --- move border
    this.card("Move a border", "Select two neighbours, then draw the area that passes from the first to the second.",
      [h("div", { class: "row" }, this.button("Draw the area", () => e.setTool("border"), { icon: "edit", enabled: () => e.selected.size === 2 })),
        h("div", { class: "row" }, this.button("Preview border change", () => void e.transfer(), { primary: true, enabled: () => e.tool === "border" && e.draft.length >= 3 }))],
      () => e.layer === "country");

    // --- ocean region
    this.card("New ocean region", "Draw the part of an ocean that becomes a region of its own.",
      [h("div", { class: "row" }, this.button("Draw the region", () => e.setTool("region"), { icon: "edit", enabled: () => e.selected.size === 1 })), labelled("Name", this.regionName),
        h("div", { class: "row" }, this.button("Preview region", () => void e.oceanRegion(this.regionName.value.trim()), { primary: true, enabled: () => e.tool === "region" && e.draft.length >= 3 }))],
      () => e.layer === "ocean");

    // --- draw a vector feature, or edit its points
    const kind = (): string => ({ river: "river", lake: "lake", city: "city", town: "town", tribal: "tribal territory" } as Record<string, string>)[e.layer] ?? "feature";
    const drawCard = this.card("Draw", "Click on the map to place points.", [
      h("div", { class: "row" }, this.button("Draw new", () => e.setTool("draw"), { icon: "plus" }), this.button("Edit points", () => e.setTool("vertices"), { icon: "edit", enabled: () => e.selected.size === 1 })),
      labelled("Name", this.drawName), h("label", { class: "switch", hidden: true }, this.drawCoastal, h("span", { text: "May touch the coast" })),
      h("div", { class: "row" }, this.button("Preview", () => void e.drawVector({ name: this.drawName.value.trim(), coastal: this.drawCoastal.checked }), { primary: true, enabled: () => (e.tool === "draw" || e.tool === "vertices") && e.draft.length >= (e.layer === "river" ? 2 : 3) })),
    ], () => isVectorLayer(e.layer), () => {
      drawCard.querySelector("h3")!.textContent = `Draw a ${kind()}`;
      drawCard.querySelector("p")!.textContent = e.layer === "river" ? "Click along the river. The SLAI Spatial Agent checks that it does not cross itself." : e.layer === "lake" ? "Click around the lake. A lake may not cross the coast unless you allow it." : `Click around the ${kind()}. The SLAI Spatial Agent checks the outline.`;
      drawCard.querySelector<HTMLElement>(".switch")!.hidden = e.layer !== "lake";
    });

    // --- properties of the one selected feature
    this.card("Properties", "Name, notes and colour of the selected feature.", [
      labelled("Name", this.propName), labelled("Notes", this.propText),
      h("div", { class: "row" }, h("label", { class: "switch" }, this.propUseColour, h("span", { text: "Own colour" })), this.propColour),
      h("div", { class: "row" }, h("label", { class: "switch" }, this.propVisible, h("span", { text: "Visible" })), h("label", { class: "switch" }, this.propLabels, h("span", { text: "Show name" }))),
      h("div", { class: "row" },
        this.button("Save properties", () => void this.saveProperties(), { primary: true, enabled: () => e.selected.size === 1 }),
        this.button("Restore original", () => void this.restore(), { enabled: () => e.selected.size === 1 }),
        this.button("Delete", () => void this.deleteSelected(), { danger: true, icon: "trash", enabled: () => !!e.single()?.geometry && !e.single()?.deleted })),
    ], () => e.layer !== "islands" && e.selected.size === 1, () => this.syncProperties());

    // --- the world as a whole
    this.card("The whole world", "", [h("div", { class: "row" }, this.button("Restore the original world", () => void this.restoreWorld(), { danger: true, icon: "refresh" }))], () => e.selected.size === 0 && e.landmasses.size === 0 && e.layer === "country");

  }

  // ------------------------------------------------------------------------------------------------------------------------------- actions needing a dialog
  private async restore(): Promise<void> {
    const f = this.e.single();
    if (!f) return;
    if (this.host.prefs().confirm_reset && !(await confirmDialog({ title: "Restore original", message: `Restore ${this.m.name(f.id)} to how it was originally extracted?`, detail: "Everything it was made from comes back. Undo reverses this.", confirmLabel: "Restore" }))) return;
    await this.e.restore(f.id);
  }

  private async restoreWorld(): Promise<void> {
    if (!(await confirmDialog({ title: "Restore the original world", message: "Replace every territorial change with the original extracted map?", detail: "You can review it first; Undo brings your changes back.", confirmLabel: "Preview restore", danger: true }))) return;
    await this.e.restore(null);
  }

  private async deleteSelected(): Promise<void> {
    const f = this.e.single();
    if (!f) return;
    if (await confirmDialog({ title: "Delete", message: `Delete ${this.m.name(f.id)}?`, detail: "Undo brings it back.", confirmLabel: "Delete", danger: true })) await this.e.remove(f.id, false);
  }

  private async saveProperties(): Promise<void> {
    const f = this.e.single();
    if (!f) return;
    const meta: Record<string, unknown> = { name: this.propName.value.trim(), description: this.propText.value, visible: this.propVisible.checked, labels: this.propLabels.checked };
    if (this.propUseColour.checked) meta["color"] = this.propColour.value;
    await this.e.setProperties(f.id, meta);
    this.propFor = -1;
    this.syncProperties();
  }

  private syncProperties(): void {
    const f = this.e.single();
    if (!f || f.id === this.propFor) return;
    this.propFor = f.id;
    this.propName.value = f.name;
    this.propText.value = f.description;
    this.propUseColour.checked = !!f.color;
    this.propColour.value = f.color ?? "#888888";
    this.propVisible.checked = f.visible;
    this.propLabels.checked = f.labels;
  }

  // ------------------------------------------------------------------------------------------------------------------------------- state
  sync(): void {
    const e = this.e, m = this.m;
    for (const [layer, b] of this.layerButtons) b.setAttribute("aria-pressed", String(e.layer === layer));
    for (const [tool, b] of this.toolButtons) { b.setAttribute("aria-pressed", String(e.tool === tool)); b.hidden = isVectorLayer(e.layer) && tool !== "pick"; }
    this.selectTools.hidden = false;
    this.status.textContent = e.message;
    this.status.className = `edit-status${e.error ? " error" : ""}`;

    const picked = e.layer === "islands" ? [...e.landmasses].map((id) => ({ id, name: m.landmassName(id) })) : [...e.selected].map((id) => ({ id, name: m.name(id) }));
    this.selectionTitle.textContent = picked.length ? `${picked.length} selected` : "Nothing selected";
    replace(this.chips, picked.length ? picked.map((p) => h("button", { class: "chip", type: "button", attrs: { "aria-label": `Deselect ${p.name}`, title: "Click to deselect" }, on: { click: () => e.toggle(p.id, true) } }, p.name, glyph("close"))) : h("span", { class: "muted", text: "Click the map, or use the Lasso or Box." }));

    this.syncOptions();
    for (const c of this.cards) { c.el.hidden = !c.show(); if (!c.el.hidden) c.refresh?.(); }
    for (const fn of this.enable) fn();
    this.renderPreview();
  }

  /** The country choices in the selects follow the world, not every keystroke. */
  private syncOptions(): void {
    const e = this.e, m = this.m;
    const key = `${m.version}|${[...e.selected].join(",")}|${e.layer}`;
    if (key === this.optionsKey) return;
    this.optionsKey = key;
    const fill = (select: HTMLSelectElement, first: string, ids: number[]): void => {
      const before = select.value;
      replace(select, h("option", { value: "", text: first }), ids.map((id) => h("option", { value: String(id), text: m.name(id) })));
      if (ids.some((id) => String(id) === before)) select.value = before;
    };
    const type = e.layer === "ocean" ? "ocean" : "country";
    fill(this.uniteKeep, "A new one (use the name above)", [...e.selected].filter((id) => m.feature(id)?.type === type));
    const all = m.territories("country").map((f) => f.id);
    fill(this.assignTarget, "A new country (use the name below)", all);
    fill(this.detachTarget, "A new country (use the name above)", all.filter((id) => !e.selected.has(id)));
  }

  private renderPreview(): void {
    const p = this.e.pending?.view;
    this.previewBox.hidden = !p;
    if (!p) return;
    const parts = p.info["parts"], moved = p.info["moved"];
    const info = [typeof parts === "number" ? `The result is made of ${plural(parts, "separate part")}.` : null, typeof moved === "number" ? `${plural(moved, "cell")} move between the two.` : null]
      .filter((line): line is string => line !== null).map((line) => h("li", { text: line }));
    replace(this.previewBox,
      h("div", { class: "card-head" }, h("h3", { text: "Review" }), h("span", { class: "badge plain", text: p.reload ? "replaces the whole world" : plural(p.cellsChanged, "cell") })),
      h("p", { text: p.label }),
      info.length ? h("ul", { class: "muted preview-info" }, info) : null,
      ...p.warnings.map((w) => h("div", { class: "notice warn" }, glyph("alert"), h("span", { class: "grow", text: w }))),
      h("div", { class: "row" },
        h("button", { class: "btn primary", type: "button", disabled: this.e.busy, on: { click: () => void this.e.confirm() } }, glyph("check"), "Apply"),
        h("button", { class: "btn", type: "button", on: { click: () => this.e.cancel() } }, "Cancel")),
    );
  }
}

export const vectorLabel = (t: VectorType): string => LAYERS.find((l) => l.layer === t)?.label ?? t;
