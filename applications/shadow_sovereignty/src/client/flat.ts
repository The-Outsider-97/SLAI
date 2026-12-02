/** The flat (equirectangular) map: the same surface pictures and the same painted overlay as the globe, with pan and zoom. It is the precise view for
 *  drawing and for lasso selection, and the view that works where WebGL2 does not. */
import { clamp } from "../../../tools/web/src/util.js";
import { h } from "../../../tools/web/src/dom.js";
import { wrapX } from "./codec.js";
import type { LonLat } from "./types.js";
import { layoutLabels, loadImage, MAP_ASSETS, textureSize, type Label, type MapView, type PointerHooks, type SceneSettings } from "./view.js";

const MAX_ZOOM = 14;

export class FlatView implements MapView {
  readonly kind = "flat" as const;
  readonly element: HTMLElement;
  readonly surface: HTMLCanvasElement;
  hooks: PointerHooks = {};
  private readonly ctx: CanvasRenderingContext2D;
  private overlay: HTMLCanvasElement | null = null;
  private images: { surface?: HTMLImageElement; borders?: HTMLImageElement } = {};
  private settings: SceneSettings = { surface: "albedo", quality: "auto", originalBorders: true, labels: true };
  private labels: readonly Label[] = [];
  private scale = 1;                                   // canvas pixels per source-map pixel
  private centre: [number, number] = [0, 0];           // the source-map pixel at the middle of the canvas
  private mapW = 2028;
  private mapH = 1014;
  private locked = false;
  private dirty = true;
  private frame = 0;
  private request = 0;
  private readonly pointers = new Map<number, [number, number]>();
  private captured = false;
  private dragStart: [number, number] | null = null;
  private moved = false;
  private pinch = 0;

  constructor() {
    this.surface = h("canvas", { class: "flat-canvas", tabindex: 0, attrs: { "aria-label": "Flat map: drag to pan, scroll to zoom, click to select. Arrow keys pan; plus and minus zoom." } });
    this.element = h("div", { class: "view view-flat", hidden: true }, this.surface);
    const ctx = this.surface.getContext("2d");
    if (!ctx) throw new Error("This browser cannot draw the flat map.");
    this.ctx = ctx;
    this.bind();
    new ResizeObserver(() => this.layout()).observe(this.element);
  }

  setMapSize(w: number, hh: number): void { this.mapW = w; this.mapH = hh; this.home(); }

  setOverlay(canvas: HTMLCanvasElement | null): void { this.overlay = canvas; this.invalidate(); }
  overlayChanged(): void { this.invalidate(); }
  setLabels(labels: readonly Label[]): void { this.labels = labels; this.invalidate(); }

  async configure(settings: SceneSettings): Promise<void> {
    this.settings = settings;
    const request = ++this.request;
    const size = textureSize(settings.quality, 4096);
    const [surface, borders] = await Promise.all([loadImage(`${MAP_ASSETS}/${settings.surface}-${size}.png`), loadImage(`${MAP_ASSETS}/borders-${size}.png`)]);
    if (request !== this.request) return;
    this.images = { surface, borders };
    this.invalidate();
  }

  degreesPerPixel(): number { return 360 / (this.mapW * this.scale); }

  focus([lon, lat]: LonLat, closeness = 2.2): void {
    this.scale = clamp(this.fit() * (6 / closeness) , this.fit(), this.fit() * MAX_ZOOM);
    this.centre = [(lon + 180) / 360 * this.mapW, (90 - lat) / 180 * this.mapH];
    this.constrain();
    this.invalidate();
  }

  home(): void { this.scale = this.fit(); this.centre = [this.mapW / 2, this.mapH / 2]; this.invalidate(); }
  zoomBy(factor: number): void { this.zoomAt(factor, this.surface.clientWidth / 2, this.surface.clientHeight / 2); }
  lock(locked: boolean): void { this.locked = locked; }

  show(visible: boolean): void {
    this.element.hidden = !visible;
    if (visible) { this.layout(); this.invalidate(); }
  }

  dispose(): void { cancelAnimationFrame(this.frame); }

  // ------------------------------------------------------------------------------------------------------------------------------- geometry
  private fit(): number { return Math.max(0.05, Math.max(this.surface.clientWidth / this.mapW, this.surface.clientHeight / this.mapH)); }

  private layout(): void {
    const r = this.element.getBoundingClientRect();
    if (r.width === 0 || r.height === 0) return;
    const dpr = window.devicePixelRatio || 1;
    this.surface.width = Math.round(r.width * dpr);
    this.surface.height = Math.round(r.height * dpr);
    if (this.scale < this.fit()) this.scale = this.fit();
    this.constrain();
    this.invalidate();
  }

  private constrain(): void {
    const halfH = this.surface.clientHeight / 2 / this.scale;
    this.centre[1] = this.mapH <= halfH * 2 ? this.mapH / 2 : clamp(this.centre[1], halfH, this.mapH - halfH);
    this.centre[0] = wrapX(this.centre[0], this.mapW);
  }

  private toMap(clientX: number, clientY: number): [number, number] {
    const r = this.surface.getBoundingClientRect();
    return [this.centre[0] + (clientX - r.left - r.width / 2) / this.scale, this.centre[1] + (clientY - r.top - r.height / 2) / this.scale];
  }

  private at(ev: MouseEvent): LonLat | null {
    const [x, y] = this.toMap(ev.clientX, ev.clientY);
    if (y < 0 || y > this.mapH) return null;
    return [wrapX(x, this.mapW) / this.mapW * 360 - 180, 90 - y / this.mapH * 180];
  }

  private zoomAt(factor: number, px: number, py: number): void {
    const before = this.toMap(px + this.surface.getBoundingClientRect().left, py + this.surface.getBoundingClientRect().top);
    this.scale = clamp(this.scale * factor, this.fit(), this.fit() * MAX_ZOOM);
    const after = this.toMap(px + this.surface.getBoundingClientRect().left, py + this.surface.getBoundingClientRect().top);
    this.centre = [this.centre[0] + before[0] - after[0], this.centre[1] + before[1] - after[1]];
    this.constrain();
    this.invalidate();
  }

  // ------------------------------------------------------------------------------------------------------------------------------- drawing
  private invalidate(): void {
    this.dirty = true;
    if (!this.frame) this.frame = requestAnimationFrame(() => { this.frame = 0; if (this.dirty) this.draw(); });
  }

  private draw(): void {
    this.dirty = false;
    const dpr = window.devicePixelRatio || 1, ctx = this.ctx, cw = this.surface.clientWidth, ch = this.surface.clientHeight;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#06090d";
    ctx.fillRect(0, 0, cw, ch);
    const s = this.scale, left = cw / 2 - this.centre[0] * s, top = ch / 2 - this.centre[1] * s, w = this.mapW * s, hh = this.mapH * s;
    ctx.imageSmoothingEnabled = s < 3;
    const copies = [-1, 0, 1].map((k) => left + k * w).filter((x) => x < cw && x + w > 0);
    for (const x of copies) {
      if (this.images.surface) ctx.drawImage(this.images.surface, x, top, w, hh);
      if (this.overlay) ctx.drawImage(this.overlay, x, top, w, hh);
      else if (this.settings.originalBorders && this.images.borders) ctx.drawImage(this.images.borders, x, top, w, hh);
    }
    if (this.settings.labels) this.drawLabels(left, top, w, hh);
  }

  private drawLabels(left: number, top: number, w: number, hh: number): void {
    const ctx = this.ctx, cw = this.surface.clientWidth, ch = this.surface.clientHeight;
    ctx.font = "13px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const placed = layoutLabels(this.labels, (l) => {
      const y = top + (90 - l.lonLat[1]) / 180 * hh;
      if (y < 0 || y > ch) return null;
      const base = (l.lonLat[0] + 180) / 360 * w;
      for (const k of [-1, 0, 1]) { const x = left + k * w + base; if (x >= 0 && x <= cw) return [x, y]; }
      return null;
    }, 110, 20, 60);
    for (const l of placed) {
      ctx.lineWidth = 3;
      ctx.strokeStyle = "rgba(7,16,27,.85)";
      ctx.strokeText(l.name, l.x, l.y);
      ctx.fillStyle = "#edf5eb";
      ctx.fillText(l.name, l.x, l.y);
    }
  }

  // ------------------------------------------------------------------------------------------------------------------------------- input
  private bind(): void {
    const s = this.surface;
    s.addEventListener("pointerdown", (ev) => {
      if (ev.button !== 0) return;
      s.setPointerCapture(ev.pointerId);
      this.pointers.set(ev.pointerId, [ev.clientX, ev.clientY]);
      this.dragStart = [ev.clientX, ev.clientY];
      this.moved = false;
      this.captured = this.pointers.size === 1 && (this.hooks.down?.(this.at(ev), ev) ?? false);
      if (this.captured) { ev.preventDefault(); return; }
      if (this.pointers.size === 2) { const p = [...this.pointers.values()] as [[number, number], [number, number]]; this.pinch = Math.hypot(p[0][0] - p[1][0], p[0][1] - p[1][1]); this.moved = true; }
    });
    s.addEventListener("pointermove", (ev) => {
      if (this.captured) { this.hooks.move?.(this.at(ev), ev); return; }
      const prev = this.pointers.get(ev.pointerId);
      if (!prev) { this.hooks.hover?.(this.at(ev), ev); return; }
      this.pointers.set(ev.pointerId, [ev.clientX, ev.clientY]);
      if (this.pointers.size === 2) {
        const p = [...this.pointers.values()] as [[number, number], [number, number]], d = Math.hypot(p[0][0] - p[1][0], p[0][1] - p[1][1]);
        if (d > 0 && this.pinch > 0) this.zoomAt(d / this.pinch, (p[0][0] + p[1][0]) / 2 - s.getBoundingClientRect().left, (p[0][1] + p[1][1]) / 2 - s.getBoundingClientRect().top);
        this.pinch = d;
        this.moved = true;
      } else if (!this.locked) {
        this.centre = [this.centre[0] - (ev.clientX - prev[0]) / this.scale, this.centre[1] - (ev.clientY - prev[1]) / this.scale];
        this.constrain();
        this.invalidate();
        if (this.dragStart && Math.hypot(ev.clientX - this.dragStart[0], ev.clientY - this.dragStart[1]) > 4) this.moved = true;
      }
    });
    s.addEventListener("pointerup", (ev) => {
      const pinched = this.pointers.size > 1;
      this.pointers.delete(ev.pointerId);
      if (this.captured) { this.captured = false; this.hooks.up?.(this.at(ev), ev); return; }
      if (!this.moved && !pinched) this.hooks.click?.(this.at(ev), ev);
    });
    s.addEventListener("pointercancel", (ev) => { this.pointers.delete(ev.pointerId); this.captured = false; this.moved = true; });
    s.addEventListener("pointerleave", () => this.hooks.hover?.(null, null));
    s.addEventListener("wheel", (ev) => {
      ev.preventDefault();
      const r = s.getBoundingClientRect();
      this.zoomAt(Math.exp(-clamp(ev.deltaY, -100, 100) * 0.0018), ev.clientX - r.left, ev.clientY - r.top);
    }, { passive: false });
    s.addEventListener("dblclick", (ev) => this.hooks.doubleClick?.(this.at(ev), ev));
    s.addEventListener("keydown", (ev) => {
      if (this.locked) return;
      const step = 60 / this.scale;
      const moves: Record<string, [number, number]> = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] };
      const move = moves[ev.key];
      if (move) { ev.preventDefault(); this.centre = [this.centre[0] + move[0], this.centre[1] + move[1]]; this.constrain(); this.invalidate(); }
      else if (ev.key === "+" || ev.key === "=") { ev.preventDefault(); this.zoomBy(1.25); }
      else if (ev.key === "-") { ev.preventDefault(); this.zoomBy(0.8); }
    });
  }
}

