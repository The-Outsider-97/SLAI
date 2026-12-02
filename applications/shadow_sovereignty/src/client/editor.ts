/** The editing session: what is selected, which tool is active, the outline being drawn, the previewed change waiting for confirmation, and the rules for
 *  entering and — always — leaving. It holds no DOM; panels read its state and the application repaints when it reports a change.
 *
 *  Leaving Edit is never blocked: ``exit()`` works at any time, in the middle of a drawing, with a preview waiting or while a request is in flight (its answer
 *  is then ignored). When there is something to lose the caller is told so by ``unsaved()`` and may ask first. */
import { floodPart } from "./components.js";
import { cellOf, distanceToSegment, insidePolygon, lonGap, lonLatOfCell, unwrapPath, wrapLon } from "./codec.js";
import type { api as Api, Operation } from "./api.js";
import { isTerritory, type WorldModel } from "./model.js";
import type { Feature, LonLat, ProposalView, VectorType } from "./types.js";
import type { PointerHooks } from "./view.js";

export type Layer = "country" | "ocean" | "islands" | VectorType;
export type Tool = "pick" | "lasso" | "box" | "parts" | "split" | "border" | "region" | "draw" | "vertices";
export type SelectMode = "inside" | "touch";
export const VECTOR_LAYERS: readonly VectorType[] = ["river", "lake", "city", "town", "tribal"];
export const isVectorLayer = (l: Layer): l is VectorType => (VECTOR_LAYERS as readonly string[]).includes(l);

export type EditorApi = Pick<typeof Api, "select" | "preview" | "apply" | "commit" | "undo" | "redo">;
export interface Pending { op: Operation; view: ProposalView }

const VERTEX_RADIUS_PX = 9;
const PICK_RADIUS_PX = 8;

export class Editor {
  active = false;
  layer: Layer = "country";
  tool: Tool = "pick";
  selectMode: SelectMode = "inside";
  snap = true;
  freehand = false;
  /** While true (Space held, or the Move view button) a drag moves the camera even with a drawing tool active. */
  navigating = false;
  readonly selected = new Set<number>();         // territories or vector features, by id
  readonly landmasses = new Set<number>();       // islands and continents, by id
  parts: Int32Array[] = [];                      // pieces chosen for detaching
  partCells: number[] = [];
  draft: LonLat[] = [];
  gesture: LonLat[] = [];                        // the lasso or box being dragged
  dragIndex = -1;
  pending: Pending | null = null;
  busy = false;
  message = "";
  error = false;
  private epoch = 0;
  private boxStart: LonLat | null = null;
  private readonly listeners = new Set<() => void>();

  constructor(readonly model: WorldModel, private readonly api: EditorApi, private readonly pixelDegrees: () => number) {}

  onChange(fn: () => void): () => void { this.listeners.add(fn); return () => this.listeners.delete(fn); }
  private emit(): void { for (const fn of [...this.listeners]) fn(); }
  say(message: string, error = false): void { this.message = message; this.error = error; this.emit(); }

  // ------------------------------------------------------------------------------------------------------------------------------- entering and leaving
  enter(): void {
    if (this.active) return;
    this.active = true;
    this.say("Pick territories on the map, or use the tools below.");
  }

  /** Whether leaving now would throw something away (a drawing, a preview, chosen parts). */
  unsaved(): boolean { return this.pending !== null || this.draft.length > 1 || this.partCells.length > 0; }

  /** Leave Edit. Always succeeds; whatever was in progress is dropped. Committed changes are already saved on the server. */
  exit(): void {
    this.epoch++;                                   // answers still on their way belong to a session that no longer exists
    this.active = false;
    this.busy = false;
    this.discard();
    this.selected.clear();
    this.landmasses.clear();
    this.tool = "pick";
    this.message = "";
    this.error = false;
    this.emit();
  }

  /** Drop the drawing, the gesture and the preview, keeping the selection and the tool. */
  discard(): void {
    this.pending = null;
    this.draft = [];
    this.gesture = [];
    this.parts = [];
    this.partCells = [];
    this.dragIndex = -1;
    this.boxStart = null;
  }

  /** Escape: back out one level — a gesture, then the preview and drawing, then the tool, then the selection, and finally Edit itself. Returns true when Edit was left. */
  back(): boolean {
    if (this.gesture.length) { this.gesture = []; this.boxStart = null; this.emit(); return false; }
    if (this.pending || this.draft.length || this.partCells.length) { this.discard(); this.say(""); return false; }
    if (this.tool !== "pick") { this.setTool("pick"); return false; }
    if (this.selected.size || this.landmasses.size) { this.clearSelection(); return false; }
    this.exit();
    return true;
  }

  // ------------------------------------------------------------------------------------------------------------------------------- layer, tool, selection
  setLayer(layer: Layer): void {
    this.layer = layer;
    this.selected.clear();
    this.landmasses.clear();
    this.discard();
    this.tool = (this.tool === "lasso" || this.tool === "box") && !isVectorLayer(layer) ? this.tool : "pick";     // lasso and box select territories and islands, not drawn features
    this.say("");
  }

  setTool(tool: Tool): void {
    this.discard();
    this.tool = tool;
    if (tool === "vertices") {
      const f = this.single();
      if (!f?.geometry) { this.tool = "pick"; return this.say("Select one river, lake, city, town or tribal territory first; territorial borders are changed with Move border.", true); }
      this.draft = f.geometry.coordinates.map((p) => [...p] as LonLat);
    }
    this.say(HELP[tool]);
  }

  single(): Feature | undefined {
    const only = this.selected.size === 1 ? [...this.selected][0] : undefined;
    return only === undefined ? undefined : this.model.feature(only);
  }

  clearSelection(): void { this.selected.clear(); this.landmasses.clear(); this.discard(); this.say(""); }

  toggle(id: number, additive: boolean): void {
    if (this.layer === "islands") {
      if (!additive) { const had = this.landmasses.has(id) && this.landmasses.size === 1; this.landmasses.clear(); if (!had) this.landmasses.add(id); } else if (!this.landmasses.delete(id)) this.landmasses.add(id);
    } else if (this.isMulti()) {
      if (!this.selected.delete(id)) this.selected.add(id);
    } else {
      const had = this.selected.has(id) && this.selected.size === 1;
      this.selected.clear();
      if (!had) this.selected.add(id);
    }
    this.pending = null;
    this.emit();
  }

  /** Territories can be collected by clicking (Unite, Assign and Move border all need several); vector features are chosen one at a time. */
  isMulti(): boolean { return this.layer === "country" || this.layer === "ocean"; }

  replaceSelection(ids: readonly number[], additive: boolean): void {
    if (!additive) this.selected.clear();
    for (const id of ids) this.selected.add(id);
    this.pending = null;
    this.emit();
  }

  // ------------------------------------------------------------------------------------------------------------------------------- what is under a point
  /** The feature of the current layer at a longitude/latitude: a territory by its cell, a vector feature by distance. */
  private featureAt(at: LonLat): number | null {
    const m = this.model;
    if (this.layer === "country" || this.layer === "ocean") {
      const id = m.ownerAt(at[0], at[1]), f = m.feature(id);
      return f && f.type === this.layer ? id : null;
    }
    if (this.layer === "islands") return m.landmassAt(at[0], at[1]) || null;
    const radius = PICK_RADIUS_PX * this.pixelDegrees();
    let best: number | null = null, bestDistance = radius;
    for (const f of m.vectors(this.layer)) {
      if (!f.visible || !f.geometry) continue;
      const pts = unwrapPath(f.geometry.coordinates);
      const near = shiftedTo(at[0], pts);
      const polygon = f.geometry.type === "Polygon";
      let d = Infinity;
      for (let i = 0; i < near.length - (polygon ? 0 : 1); i++) d = Math.min(d, distanceToSegment(at, near[i] as LonLat, near[(i + 1) % near.length] as LonLat));
      if (polygon && insidePolygon(at, near)) d = 0;
      if (d < bestDistance) { best = f.id; bestDistance = d; }
    }
    return best;
  }

  /** Move the point of an outline onto the nearest ownership border (or existing river/lake vertex) within a few cells. */
  private snapped(at: LonLat): LonLat {
    if (!this.snap) return at;
    const { w, h, owners } = this.model, c = cellOf(at[0], at[1], w, h), x0 = c % w, y0 = Math.floor(c / w);
    let best: number | null = null, bestD = 36;
    for (let dy = -5; dy <= 5; dy++) {
      const y = y0 + dy;
      if (y < 0 || y >= h) continue;
      for (let dx = -5; dx <= 5; dx++) {
        const x = (((x0 + dx) % w) + w) % w, i = y * w + x, d = dx * dx + dy * dy;
        if (d >= bestD) continue;
        const o = owners[i] as number;
        if (owners[y * w + (x + 1) % w] !== o || owners[y * w + (x + w - 1) % w] !== o || (y + 1 < h && owners[i + w] !== o) || (y > 0 && owners[i - w] !== o)) { best = i; bestD = d; }
      }
    }
    return best === null ? at : lonLatOfCell(best, w, h);
  }

  // ------------------------------------------------------------------------------------------------------------------------------- pointer hooks
  hooks(): PointerHooks {
    return {
      click: (at, ev) => { if (this.active && at && this.tool === "pick") this.clickAt(at, ev.shiftKey || ev.ctrlKey || ev.metaKey); else if (this.active && at && this.tool === "parts") this.togglePart(at); },
      down: (at, ev) => this.pointerDown(at, ev),
      move: (at, ev) => this.pointerMove(at, ev),
      up: (at) => this.pointerUp(at),
    };
  }

  clickAt(at: LonLat, additive: boolean): void {
    const id = this.featureAt(at);
    if (id === null) return this.say(this.layer === "islands" ? "That is open water. Click an island or continent." : isVectorLayer(this.layer) ? "Nothing of that kind is here. Click right on a feature." : `Click ${this.layer === "ocean" ? "an ocean" : "a country"} (borders and the other kind of territory are not selectable in this layer).`);
    this.toggle(id, additive);
    const f = this.model.feature(id);
    if (this.layer === "islands") this.say(`${this.model.landmassName(id)}: owned by ${this.model.ownersOfLandmass(id).map((o) => this.model.name(o.id)).join(", ") || "nobody"}.`);
    else if (f) this.say(f.geometry ? `${f.name || f.type} · ${f.status}` : `${this.model.name(id)} · ${this.model.stats.get(id)?.cells ?? 0} cells`);
  }

  private pointerDown(at: LonLat | null, ev: PointerEvent): boolean {
    if (!this.active || this.busy || this.navigating) return false;
    if (this.tool === "lasso" && at) { this.gesture = [at]; this.emit(); return true; }
    if (this.tool === "box" && at) { this.boxStart = at; this.gesture = box(at, at); this.emit(); return true; }
    if (!this.drawing() || !at) return false;
    const radius = VERTEX_RADIUS_PX * this.pixelDegrees(), p = this.snapped(at);
    const near = this.draft.findIndex((v) => Math.hypot(lonGap(v[0], p[0]), v[1] - p[1]) < radius);
    if (ev.altKey && near >= 0) { this.draft.splice(near, 1); this.pending = null; this.emit(); }
    else if (near >= 0) this.dragIndex = near;
    else if (ev.shiftKey && this.draft.length > 1) {
      const pts = unwrapPath(this.draft), q = shiftedTo(p[0], pts);
      let index = 0, best = Infinity;
      for (let i = 0; i < q.length - 1; i++) { const d = distanceToSegment(p, q[i] as LonLat, q[i + 1] as LonLat); if (d < best) { best = d; index = i + 1; } }
      this.draft.splice(index, 0, p);
      this.dragIndex = index;
    } else { this.draft.push(p); this.dragIndex = this.freehand ? -1 : this.draft.length - 1; }
    this.pending = null;
    this.emit();
    return true;
  }

  private pointerMove(at: LonLat | null, ev: PointerEvent): void {
    if (!at || !this.active) return;
    if (this.tool === "lasso") { const last = this.gesture[this.gesture.length - 1]; if (!last || Math.hypot(lonGap(at[0], last[0]), at[1] - last[1]) > this.pixelDegrees() * 3) { this.gesture.push(at); this.emit(); } return; }
    if (this.tool === "box" && this.boxStart) { this.gesture = box(this.boxStart, at); this.emit(); return; }
    if (!ev.buttons || !this.drawing()) return;
    const p = this.snapped(at);
    if (this.dragIndex >= 0) this.draft[this.dragIndex] = p;
    else if (this.freehand) { const last = this.draft[this.draft.length - 1]; if (!last || Math.hypot(lonGap(p[0], last[0]), p[1] - last[1]) > this.pixelDegrees() * 6) this.draft.push(p); }
    this.pending = null;
    this.emit();
  }

  private pointerUp(at: LonLat | null): void {
    this.dragIndex = -1;
    const shape = this.gesture;
    if ((this.tool === "lasso" || this.tool === "box") && shape.length) {
      this.gesture = [];
      this.boxStart = null;
      if (shape.length < 3 || (this.tool === "box" && Math.abs(shape[0]![0] - shape[2]![0]) < this.pixelDegrees() * 3 && Math.abs(shape[0]![1] - shape[2]![1]) < this.pixelDegrees() * 3)) {
        if (at) this.clickAt(at, false);                              // a tiny drag is a click
        return;
      }
      void this.selectInside(shape);
    } else this.emit();
  }

  /** Whether the outline being drawn is a closed area (otherwise an open line). */
  draftClosed(): boolean {
    if (this.tool === "split") return false;
    if (this.tool === "vertices") return this.single()?.geometry?.type === "Polygon";
    return this.tool !== "draw" || this.layer !== "river";
  }

  drawing(): boolean { return this.tool === "split" || this.tool === "border" || this.tool === "region" || this.tool === "draw" || this.tool === "vertices"; }

  private async selectInside(shape: LonLat[]): Promise<void> {
    const epoch = this.epoch;
    this.busy = true;
    this.emit();
    try {
      const reply = await this.api.select(shape.map((p) => [wrapLon(p[0]), p[1]]));
      if (epoch !== this.epoch) return;
      if (this.layer === "islands") {
        this.landmasses.clear();
        for (const l of reply.landmasses) this.landmasses.add(l.id);
        this.say(`${reply.landmasses.length} island${reply.landmasses.length === 1 ? "" : "s"} selected.`);
      } else {
        const kind = this.layer === "ocean" ? "ocean" : "country";
        const ids = reply.territories.filter((t) => {
          const f = this.model.feature(t.id), total = this.model.stats.get(t.id)?.cells ?? t.cells;
          return f?.type === kind && (this.selectMode === "touch" || t.cells * 2 >= total);
        }).map((t) => t.id);
        this.replaceSelection(ids, false);
        this.say(ids.length ? `${ids.length} ${kind === "ocean" ? "ocean region" : "countr"}${kind === "ocean" ? (ids.length === 1 ? "" : "s") : ids.length === 1 ? "y" : "ies"} selected.` : "Nothing selected: no territory lies mostly inside that outline.", !ids.length);
      }
    } catch (error) { if (epoch === this.epoch) this.say(messageOf(error), true); }
    finally { if (epoch === this.epoch) { this.busy = false; this.emit(); } }
  }

  /** Choose or drop one piece (an island or exclave) of the selected territory, for Detach. */
  private togglePart(at: LonLat): void {
    const f = this.single();
    if (!f || !isTerritory(f)) return this.say("Select one territory first, then click the pieces to detach.", true);
    const { w, h, owners } = this.model, cell = cellOf(at[0], at[1], w, h);
    if (owners[cell] !== f.id) return this.say(`That is not part of ${this.model.name(f.id)}.`, true);
    const have = this.parts.findIndex((p) => p.includes(cell));
    if (have >= 0) { this.parts.splice(have, 1); this.partCells.splice(have, 1); } else { this.parts.push(floodPart(owners, w, h, cell)); this.partCells.push(cell); }
    this.pending = null;
    this.say(`${this.parts.length} piece${this.parts.length === 1 ? "" : "s"} chosen.`);
  }

  // ------------------------------------------------------------------------------------------------------------------------------- operations
  private ids(): number[] { return [...this.selected]; }
  private points(): number[][] { return this.draft.map((p) => [wrapLon(p[0]), p[1]]); }

  unite(name: string, keep: number | null): Promise<void> { return this.run("merge", { ids: this.ids(), name, keep }); }
  assign(target: number | null, name: string): Promise<void> { return this.run("assign", { landmasses: [...this.landmasses], target, name }); }
  detach(name: string, target: number | null): Promise<void> {
    const f = this.single();
    return this.run("detach", { id: f?.id, cells: this.partCells, name, target });
  }
  split(name: string): Promise<void> { return this.run("split", { id: this.single()?.id, points: this.points(), name }); }
  transfer(): Promise<void> { return this.run("transfer", { ids: this.ids(), points: this.points() }); }
  oceanRegion(name: string): Promise<void> { return this.run("ocean", { id: this.single()?.id, points: this.points(), name }); }
  drawVector(meta: Record<string, unknown>): Promise<void> {
    const edited = this.tool === "vertices" ? this.single() : undefined;
    return this.run("vector", { type: edited?.type ?? this.layer, points: this.points(), meta, id: edited?.id ?? null });
  }
  restore(id: number | null): Promise<void> { return this.run("reset", { id }); }
  importProject(project: unknown): Promise<void> { return this.run("import", { project }); }
  importNames(names: Record<string, string>): Promise<void> { return this.run("import", { names }); }

  /** Change the properties of one feature at once (name, colour, notes, visibility). Nothing to review, so it is applied directly. */
  async setProperties(id: number, meta: Record<string, unknown>): Promise<void> {
    await this.guarded(async (epoch) => {
      const done = await this.api.apply("properties", { id, meta });
      if (epoch !== this.epoch) return;
      await this.model.applyCommitted(done);
      this.say("Saved.");
    });
  }

  async remove(id: number, restore: boolean): Promise<void> {
    await this.guarded(async (epoch) => {
      const done = await this.api.apply("remove", { id, restore });
      if (epoch !== this.epoch) return;
      await this.model.applyCommitted(done);
      if (!restore) this.selected.delete(id);
      this.say(restore ? "Restored." : "Deleted. Undo brings it back.");
    });
  }

  private async run(op: Operation, body: Record<string, unknown>): Promise<void> {
    await this.guarded(async (epoch) => {
      const view = await this.api.preview(op, body);
      if (epoch !== this.epoch) return;
      this.pending = { op, view };
      this.say(view.label);
    });
  }

  /** Apply the previewed change. The server refuses a preview made for a revision that has since changed, so a stale one can never be applied. */
  async confirm(): Promise<void> {
    const pending = this.pending;
    if (!pending) return;
    await this.guarded(async (epoch) => {
      const done = await this.api.commit(pending.view.token);
      if (epoch !== this.epoch) return;
      const created = done.created;
      await this.model.applyCommitted(done);
      this.discard();
      this.landmasses.clear();
      this.selected.clear();
      if (!done.reload) for (const id of created) if (this.model.stats.has(id) || this.model.feature(id)?.geometry) this.selected.add(id);
      const target = done.info["target"];
      if (typeof target === "number" && this.model.stats.has(target)) { this.selected.clear(); this.selected.add(target); }
      this.say(`${done.label}. Saved.`);
    });
  }

  cancel(): void { this.discard(); if (this.tool === "vertices") this.setTool("pick"); else this.say(""); }

  async undo(): Promise<void> { await this.travel(() => this.api.undo()); }
  async redo(): Promise<void> { await this.travel(() => this.api.redo()); }

  private async travel(call: () => ReturnType<EditorApi["undo"]>): Promise<void> {
    await this.guarded(async (epoch) => {
      const step = await call();
      if (epoch !== this.epoch) return;
      this.model.applyHistory(step);
      this.discard();
      this.selected.clear();
      this.landmasses.clear();
      this.say(`${step.direction < 0 ? "Undid" : "Redid"}: ${step.label}.`);
    });
  }

  private async guarded(work: (epoch: number) => Promise<void>): Promise<void> {
    if (this.busy) return;
    const epoch = this.epoch;
    this.busy = true;
    this.emit();
    try { await work(epoch); }
    catch (error) { if (epoch === this.epoch) this.say(messageOf(error), true); }
    finally { if (epoch === this.epoch) { this.busy = false; this.emit(); } }
  }

  // ------------------------------------------------------------------------------------------------------------------------------- what to paint
  /** Ownership with the previewed change applied (so the preview shows the result), or ``null`` when there is none. */
  previewOwners(): Uint32Array | null {
    const p = this.pending?.view;
    if (!p || p.reload) return null;
    const out = this.model.owners.slice();
    for (const [start, count, , now] of p.patch) out.fill(now, start, start + count);
    return out;
  }

  previewFeatures(): Map<number, Feature> | undefined {
    const p = this.pending?.view;
    return p ? new Map(p.features.map((f) => [f.id, f])) : undefined;
  }

  highlighted(): Set<number> { return new Set(this.pending?.view.created ?? []); }
}

const HELP: Record<Tool, string> = {
  pick: "Click to select. Shift-click adds or removes more.",
  lasso: "Drag around the territories to select them.",
  box: "Drag a rectangle around the territories to select them.",
  parts: "Click the islands or exclaves of the selected territory that should leave it.",
  split: "Select one territory, then draw a line through its outer boundary on both sides. Click to add points; drag a point to move it.",
  border: "Select two neighbours, then draw the area that moves from the first to the second.",
  region: "Select an ocean, then draw the part of it that becomes its own region.",
  draw: "Click to place points. Shift-click an edge adds a point, Alt-click a point removes it.",
  vertices: "Drag points to move them. Shift-click an edge adds a point, Alt-click a point removes it.",
};

function box(a: LonLat, b: LonLat): LonLat[] { return [[a[0], a[1]], [b[0], a[1]], [b[0], b[1]], [a[0], b[1]]]; }

/** The path moved by whole turns so it lies next to a longitude (the date line makes the same river appear 360° away). */
function shiftedTo(lon: number, pts: readonly LonLat[]): LonLat[] {
  const mid = pts.reduce((a, p) => a + p[0], 0) / Math.max(1, pts.length), turns = Math.round((lon - mid) / 360);
  return pts.map((p) => [p[0] + turns * 360, p[1]] as LonLat);
}

export function messageOf(error: unknown): string {
  if (error && typeof error === "object" && "friendly" in error) return String((error as { friendly: string }).friendly);
  return error instanceof Error ? error.message : "Something went wrong.";
}
