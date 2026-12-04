/** Paints the political map into a canvas the size of the source grid: territory colours, borders, selection, vector features and the drawing in progress.
 *  Both views (globe texture, flat map) show this one canvas, so what is painted is the same everywhere. */
import { hexToRgb, mix, rgba, territoryColor, unwrapPath } from "./codec.js";
import type { WorldModel } from "./model.js";
import type { Feature, LonLat, VectorType } from "./types.js";

export const VECTOR_COLORS: Record<VectorType, string> = { river: "#549fd0", lake: "#4388af", city: "#e1b472", town: "#a6c98a", tribal: "#bd9ccf" };
export const OCEAN_COLOR = "#568aaa";

export interface Draft { points: readonly LonLat[]; closed: boolean }

export interface PaintOptions {
  /** Ownership to paint instead of the model's (a preview). */
  owners?: Uint32Array;
  /** Records that replace or extend the model's (a preview's changed and created features). */
  features?: ReadonlyMap<number, Feature>;
  selected: ReadonlySet<number>;
  landmasses: ReadonlySet<number>;
  /** Cells to mark (the parts chosen for detaching). */
  cells?: readonly Int32Array[];
  highlight: ReadonlySet<number>;
  /** Fill territories with colour. Off draws only borders and the selection (the globe's own surface stays visible). */
  political: boolean;
  opacity: number;
  borders: boolean;
  vectors: boolean;
  draft: Draft | null;
  /** Index of the draft vertex being edited, drawn larger. */
  active: number;
}

export class OverlayPainter {
  readonly canvas = document.createElement("canvas");
  private readonly ctx: CanvasRenderingContext2D;
  private image: ImageData;
  private cleanup: HTMLImageElement | null = null;

  constructor(readonly w: number, readonly h: number) {
    this.canvas.width = w;
    this.canvas.height = h;
    const ctx = this.canvas.getContext("2d", { willReadFrequently: false });
    if (!ctx) throw new Error("This browser cannot paint the map.");
    this.ctx = ctx;
    this.image = ctx.createImageData(w, h);
  }

  /** The image that hides original water an edit has removed or replaced (loaded once; absent files simply mean no hiding). */
  setCleanup(image: HTMLImageElement | null): void { this.cleanup = image; }

  paint(model: WorldModel, o: PaintOptions): void {
    const { w, h } = this, owners = o.owners ?? model.owners, feats = o.features;
    const get = (id: number): Feature | undefined => feats?.get(id) ?? model.features.get(id);
    let top = 0;
    for (const id of model.features.keys()) if (id > top) top = id;
    if (feats) for (const id of feats.keys()) if (id > top) top = id;
    const table = new Uint32Array(top + 1), edge = new Uint32Array(top + 1);
    const amber = [255, 204, 128] as const;
    for (const [id, f] of model.features) fill(id, f);
    if (feats) for (const [id, f] of feats) fill(id, f);

    function fill(id: number, f: Feature): void {
      if (f.deleted || (f.type !== "country" && f.type !== "ocean")) return;
      const base = f.color ? hexToRgb(f.color) : f.type === "ocean" ? hexToRgb(OCEAN_COLOR) : territoryColor(id);
      const chosen = o.selected.has(id), lit = o.highlight.has(id);
      const colour = chosen ? mix(base, [255, 255, 255], 0.35) : lit ? mix(base, amber, 0.45) : base;
      const alpha = !o.political ? (chosen || lit ? 150 : 0) : f.type === "ocean" ? (chosen || lit ? 150 : 38) : chosen || lit ? 205 : Math.round(255 * o.opacity);
      table[id] = rgba(colour[0], colour[1], colour[2], alpha);
      edge[id] = chosen ? rgba(255, 238, 190, 255) : lit ? rgba(255, 204, 128, 255) : rgba(10, 14, 12, f.type === "ocean" ? 90 : 215);
    }

    const out = new Uint32Array(this.image.data.buffer);
    const picked = o.landmasses.size > 0 ? model.landmass : null;
    const mark = rgba(255, 214, 120, 190);
    for (let y = 0; y < h; y++) {
      const row = y * w, below = y < h - 1 ? row + w : row;
      for (let x = 0; x < w; x++) {
        const i = row + x, id = owners[i] as number;
        let px = table[id] ?? 0;
        if (o.borders) {
          const right = owners[row + (x + 1 === w ? 0 : x + 1)] as number, down = owners[below + x] as number;
          if (right !== id || down !== id) {
            if ((edge[id] as number) !== 0) px = edgeOf(id, right !== id ? right : down);
          }
        }
        if (picked && o.landmasses.has(picked[i] as number)) px = mark;
        out[i] = px;
      }
    }
    function edgeOf(id: number, other: number): number {
      const a = edge[id] as number, b = edge[other] as number;
      return o.selected.has(id) || o.highlight.has(id) ? a : o.selected.has(other) || o.highlight.has(other) ? b : a;
    }
    if (o.cells) for (const group of o.cells) for (const i of group) out[i] = mark;
    this.ctx.putImageData(this.image, 0, 0);
    if (this.cleanup) this.hideRemovedWater(model, feats);
    if (o.vectors) this.drawVectors(model, o, feats);
    if (o.draft && o.draft.points.length) this.drawPath(o.draft.points, o.draft.closed, "#ffcc80", true, true, o.active);
  }

  private hideRemovedWater(model: WorldModel, feats: ReadonlyMap<number, Feature> | undefined): void {
    const mask = document.createElement("canvas");
    mask.width = this.w;
    mask.height = this.h;
    const mc = mask.getContext("2d");
    if (!mc || !this.cleanup) return;
    mc.fillStyle = "#fff";
    let any = false;
    for (const base of model.features.values()) {
      const f = feats?.get(base.id) ?? base;
      if (!f.sourceRaster || (!f.deleted && f.visible && !isChanged(f))) continue;
      any = true;
      for (const [start, count] of f.sourceRaster) {
        let at = start, left = count;
        while (left > 0) { const x = at % this.w, n = Math.min(left, this.w - x); mc.fillRect(x, Math.floor(at / this.w), n, 1); at += n; left -= n; }
      }
    }
    if (!any) return;
    mc.globalCompositeOperation = "source-in";
    mc.drawImage(this.cleanup, 0, 0, this.w, this.h);
    this.ctx.drawImage(mask, 0, 0);
  }

  private drawVectors(model: WorldModel, o: PaintOptions, feats: ReadonlyMap<number, Feature> | undefined): void {
    const all = new Map(model.features);
    if (feats) for (const [id, f] of feats) all.set(id, f);
    for (const f of all.values()) {
      if (!f.geometry || f.deleted || !f.visible) continue;
      if (f.sourceRaster && !isChanged(f) && !o.selected.has(f.id)) continue;           // the traced original is already in the albedo
      this.drawPath(f.geometry.coordinates, f.geometry.type === "Polygon", f.color ?? VECTOR_COLORS[f.type as VectorType] ?? "#ffffff", o.selected.has(f.id) || o.highlight.has(f.id), false, -1);
    }
  }

  private drawPath(points: readonly LonLat[], closed: boolean, color: string, strong: boolean, handles: boolean, active: number): void {
    const p = unwrapPath(points).map(([lon, lat]) => [(lon + 180) / 360 * this.w, (90 - lat) / 180 * this.h] as const);
    const ctx = this.ctx;
    for (const offset of [-this.w, 0, this.w]) {
      ctx.beginPath();
      p.forEach(([x, y], i) => (i ? ctx.lineTo(x + offset, y) : ctx.moveTo(x + offset, y)));
      if (closed && p.length > 2) ctx.closePath();
      ctx.strokeStyle = color;
      ctx.lineWidth = strong ? 3 : 1.5;
      if (closed && p.length > 2) { ctx.globalAlpha = 0.25; ctx.fillStyle = color; ctx.fill("evenodd"); ctx.globalAlpha = 1; }
      ctx.stroke();
      if (handles) p.forEach(([x, y], i) => { ctx.beginPath(); ctx.arc(x + offset, y, i === active ? 6 : 4, 0, Math.PI * 2); ctx.fillStyle = i === active ? "#ffffff" : "#ffe7ba"; ctx.fill(); });
    }
  }
}

/** A traced original that has been edited or restyled (so its overlay is drawn and the water under it hidden). */
export function isChanged(f: Feature): boolean { return f.status === "authored" || !!f.color; }
