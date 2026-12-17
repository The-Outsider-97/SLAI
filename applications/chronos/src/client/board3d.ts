/** The 3D board: the same game as the flat board, drawn as the ``.sgeo`` models on a board tilted 30° with its far edge raised, the opponent's pieces on that far edge.
 *  What is shown, the highlights and what a click does come from ``board-model.ts`` (shared with the flat board); this file only draws them and turns the pointer into
 *  the same calls. Left button: select a piece or a tile, or drag a piece onto a tile to plan it. Right button: take a planned move back (a click) or turn the view
 *  (a drag). Middle button or a drag on the board's background: turn the view. Wheel: zoom. Keyboard: arrows move a cursor, Enter selects, Delete takes a move back. */
import { h } from "../../../tools/web/src/dom.js";
import { api } from "./api.js";
import type { App } from "./app.js";
import type { BoardModel } from "./board-model.js";
import { FOV as _FOV, HOME, boardRay, clampView, frameFor, hitCylinder, hitSurface, project, tileAt, tileCentre, type Frame, type View } from "./camera3d.js";
import type { BoardPack, PiecesPack } from "./model3d.js";
import { Scene3D, type Instance, type Look, type Mark, type Ribbon, type Rgba, type SceneFrame } from "./scene3d.js";
import { KIND_SYMBOL, indexOf, tileOf, tileName, viewFlip } from "./logic.js";
import type { Piece } from "./types.js";

void _FOV;
const COLS = "ABCDEFGHIJKLMNO";
const LOOKS: Record<string, Look> = {
  dark: { sky: [0.34, 0.37, 0.46], ground: [0.12, 0.13, 0.17], key: 0.78, keyDir: [-0.35, -0.45, 0.82], spec: 0.55 },
  rulebook: { sky: [0.46, 0.48, 0.52], ground: [0.22, 0.22, 0.24], key: 0.62, keyDir: [-0.35, -0.45, 0.82], spec: 0.35 },
};
const SIDE_COLOR: Rgba[] = [[0.30, 0.62, 1.0, 1], [0.96, 0.96, 0.98, 1]];
const HINT: Rgba = [1.0, 0.82, 0.30, 1];
const HOP = 0.38;

export interface Board3DHooks { failed: (reason: string) => void }

interface Anim {
  piece: Piece; x: number; y: number; alpha: number; lift: number;
  fx: number; fy: number; tx: number; ty: number; fa: number; ta: number; t0: number; dur: number; moving: boolean; tile: number;
}
interface Press { pointerId: number; x: number; y: number; button: number; piece: Piece | null; tile: number | null; moved: boolean; mode: "press" | "piece" | "orbit" }

export class Board3D {
  readonly el: HTMLElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly labels: HTMLCanvasElement;
  private readonly live: HTMLElement;
  private readonly note: HTMLElement;
  private scene: Scene3D | null = null;
  private boardPack: BoardPack | null = null;
  private piecesPack: PiecesPack | null = null;
  private boardKey = "";
  private piecesKey = "";
  private view: View = { ...HOME };
  private frame: Frame | null = null;
  private anims = new Map<string, Anim>();
  private animKey = "";
  private width = 1;
  private height = 1;
  private dpr = 1;
  private raf = 0;
  private active = false;
  private observer: ResizeObserver | null = null;
  private press: Press | null = null;
  private hoverTile: number | null = null;
  private hoverId: string | null = null;
  private cursor = -1;
  private focused = false;
  private ghost: { x: number; y: number; piece: Piece } | null = null;
  private dead = false;

  constructor(private readonly app: App, private readonly model: BoardModel, private readonly hooks: Board3DHooks) {
    this.canvas = h("canvas", { class: "gl", tabIndex: 0, attrs: { role: "application", "aria-label": "3D board. Arrow keys move the cursor, Enter selects, Delete takes a planned move back." } });
    this.labels = h("canvas", { class: "labels", attrs: { "aria-hidden": "true" } });
    this.live = h("div", { class: "sr-only", attrs: { "aria-live": "polite" } });
    this.note = h("div", { class: "board3d-note", text: "Loading the 3D models ..." });
    this.el = h("div", { class: "board3d", hidden: true }, this.canvas, this.labels, this.note, this.live);
    const c = this.canvas;
    c.addEventListener("pointerdown", (e) => this.down(e));
    c.addEventListener("pointermove", (e) => this.move(e));
    c.addEventListener("pointerup", (e) => this.up(e));
    c.addEventListener("pointercancel", () => { this.press = null; this.ghost = null; this.request(); });
    c.addEventListener("pointerleave", () => { if (!this.press) { this.hoverTile = null; this.hoverId = null; this.request(); } });
    c.addEventListener("contextmenu", (e) => e.preventDefault());
    c.addEventListener("wheel", (e) => { e.preventDefault(); this.zoom(Math.exp(e.deltaY * 0.0012)); }, { passive: false });
    c.addEventListener("keydown", (e) => this.key(e));
    c.addEventListener("focus", () => { this.focused = true; if (this.cursor < 0) this.cursor = this.centreTile(); this.say(); this.request(); });
    c.addEventListener("blur", () => { this.focused = false; this.request(); });
    c.addEventListener("webglcontextlost", (e) => { e.preventDefault(); this.scene = null; });
    c.addEventListener("webglcontextrestored", () => { this.restore(); });
  }

  // ------------------------------------------------------------------------------------------------------------------------------------ life cycle
  /** Called whenever the game or the settings change. */
  update(): void {
    const on = this.app.view === "3d" && !this.dead;
    this.el.hidden = !on;
    if (!on) { this.active = false; return; }
    if (!this.active) { this.active = true; this.observe(); }
    if (!this.ensureScene()) return;
    void this.loadModels();
    this.syncPieces();
    this.request();
  }

  private observe(): void {
    if (!this.observer) { this.observer = new ResizeObserver(() => { this.measure(); this.request(); }); this.observer.observe(this.el); }
    this.measure();
  }
  private measure(): void {
    const r = this.el.getBoundingClientRect();
    this.width = Math.max(1, Math.round(r.width));
    this.height = Math.max(1, Math.round(r.height));
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.scene?.resize(this.width, this.height, this.dpr);
    this.labels.width = Math.round(this.width * this.dpr);
    this.labels.height = Math.round(this.height * this.dpr);
  }

  private ensureScene(): boolean {
    if (this.scene) return true;
    try { this.scene = Scene3D.create(this.canvas); } catch (error) { this.fail(error instanceof Error ? error.message : String(error)); return false; }
    if (!this.scene) { this.fail("WebGL 2 is not available in this browser."); return false; }
    this.measure();
    if (this.boardPack) this.scene.setBoard(this.boardPack);
    if (this.piecesPack) this.scene.setPieces(this.piecesPack);
    return true;
  }
  private restore(): void {
    this.scene = null;
    if (this.active && this.ensureScene()) this.request();
  }
  private fail(reason: string): void {
    this.dead = true;
    this.active = false;
    this.el.hidden = true;
    this.hooks.failed(reason);
  }

  private async loadModels(): Promise<void> {
    const style = this.app.boardStyle, size = this.app.size;
    const bk = `${style}/${size}`, pk = style;
    try {
      if (bk !== this.boardKey) {
        this.boardKey = bk;
        const pack = await api.board(style, size);
        if (this.boardKey !== bk) return;
        this.boardPack = pack;
        this.scene?.setBoard(pack);
      }
      if (pk !== this.piecesKey) {
        this.piecesKey = pk;
        const pack = await api.pieces(style);
        if (this.piecesKey !== pk) return;
        this.piecesPack = pack;
        this.scene?.setPieces(pack);
      }
    } catch (error) {
      this.boardKey = ""; this.piecesKey = "";
      this.fail(error instanceof Error ? error.message : "The 3D models could not be loaded.");
      return;
    }
    this.syncPieces();
    this.request();
  }

  resetView(): void { this.view = { ...HOME }; this.request(); }
  private zoom(k: number): void { this.view = clampView({ ...this.view, zoom: this.view.zoom * k }); this.request(); }

  // ------------------------------------------------------------------------------------------------------------------------------------ pieces
  private get flip(): boolean { return viewFlip(this.app.viewer); }
  private spot(tile: number): { x: number; y: number } { const t = tileOf(this.app.size, tile); return tileCentre(this.app.size, t.row, t.col); }

  /** Bring the animated pieces in line with what is shown: a piece whose tile changed hops there, one that left the board fades out. */
  private syncPieces(): void {
    const app = this.app;
    const shown = this.model.sync();
    const key = `${app.match?.id ?? ""}/${app.size}`;
    if (key !== this.animKey) { this.animKey = key; this.anims.clear(); }
    const now = performance.now();
    const dur = app.animate ? Math.min(app.prefNum("playback_ms", 650) * 0.7, 480) : 0;
    for (const piece of shown) {
      const gone = piece.tile < 0;
      let a = this.anims.get(piece.id);
      if (!a) {
        const at = gone ? { x: 0, y: 0 } : this.spot(piece.tile);
        a = { piece, x: at.x, y: at.y, alpha: gone ? 0 : 1, lift: 0, fx: at.x, fy: at.y, tx: at.x, ty: at.y, fa: gone ? 0 : 1, ta: gone ? 0 : 1, t0: now, dur: 0, moving: false, tile: piece.tile };
        this.anims.set(piece.id, a);
        continue;
      }
      a.piece = piece;
      if (a.tile === piece.tile) continue;
      this.sample(a, now);
      a.fx = a.x; a.fy = a.y; a.fa = a.alpha; a.t0 = now; a.dur = dur; a.tile = piece.tile;
      if (gone) { a.tx = a.x; a.ty = a.y; a.ta = 0; a.moving = false; }
      else {
        const at = this.spot(piece.tile);
        a.tx = at.x; a.ty = at.y; a.ta = 1;
        a.moving = a.fa > 0.5;
        if (a.fa <= 0.5) { a.fx = at.x; a.fy = at.y; }
      }
      if (dur === 0) { a.fx = a.tx; a.fy = a.ty; a.fa = a.ta; }
    }
  }

  /** Where a piece is at ``now``; writes ``x``, ``y`` and ``alpha``, returns whether it is still on its way. */
  private sample(a: Anim, now: number): boolean {
    const p = a.dur > 0 ? Math.min(1, Math.max(0, (now - a.t0) / a.dur)) : 1;
    const e = p * p * (3 - 2 * p);
    a.x = a.fx + (a.tx - a.fx) * e;
    a.y = a.fy + (a.ty - a.fy) * e;
    a.alpha = a.fa + (a.ta - a.fa) * e;
    return p < 1;
  }

  // ------------------------------------------------------------------------------------------------------------------------------------ drawing
  private request(): void {
    if (this.raf || !this.active) return;
    this.raf = requestAnimationFrame((t) => { this.raf = 0; this.tick(t); });
  }

  private tick(_t: number): void {
    if (!this.active || this.dead) return;
    const scene = this.scene, bp = this.boardPack, pp = this.piecesPack;
    this.note.hidden = !!(scene?.ready && bp && pp);
    if (!scene || !bp || !pp || !scene.ready) return;
    const now = performance.now();
    let again = false;
    const instances: Instance[] = [];
    const app = this.app;
    const size = app.size;
    const sel = app.selected;
    for (const a of this.anims.values()) {
      if (this.sample(a, now)) again = true;
      const target = a.piece.id === sel ? 0.13 : a.piece.id === this.hoverId && app.canInteract && this.model.mine(a.piece) ? 0.05 : 0;
      if (Math.abs(a.lift - target) > 0.002) { a.lift += (target - a.lift) * 0.35; again = true; } else a.lift = target;
      if (a.alpha < 0.01) continue;
      const p = a.dur > 0 ? Math.min(1, Math.max(0, (now - a.t0) / a.dur)) : 1;
      const hop = a.moving ? Math.sin(Math.PI * p) * HOP : 0;
      instances.push({ shape: `${a.piece.kind}:${a.piece.side}`, x: a.x, y: a.y, z: pp.pieces[`${a.piece.kind}:${a.piece.side}`] ? bp.surfaceZ + a.lift + hop : 0, yaw: a.piece.side === 0 ? Math.PI : 0, scale: 0.7 + 0.3 * a.alpha, alpha: a.alpha });
    }
    // planned moves show the piece where it is going, faintly
    if (app.canPlan) {
      for (const mv of app.draft.moves) {
        const piece = [...this.anims.values()].find((q) => q.piece.id === mv.piece)?.piece;
        if (!piece) continue;
        const at = tileCentre(size, mv.to[0], mv.to[1]);
        instances.push({ shape: `${piece.kind}:${piece.side}`, x: at.x, y: at.y, z: bp.surfaceZ, yaw: piece.side === 0 ? Math.PI : 0, scale: 1, alpha: 0.32 });
      }
    }
    if (this.ghost) instances.push({ shape: `${this.ghost.piece.kind}:${this.ghost.piece.side}`, x: this.ghost.x, y: this.ghost.y, z: bp.surfaceZ + 0.2, yaw: this.ghost.piece.side === 0 ? Math.PI : 0, scale: 1, alpha: 0.75 });
    const top = Math.max(...Object.values(pp.pieces).map((s) => s.top), pp.height) + bp.surfaceZ + HOP + 0.2;
    this.view = clampView(this.view);
    const frame = frameFor(this.view, size, bp.frame, top, this.width / this.height, this.flip);
    this.frame = frame;
    const look = LOOKS[app.boardStyle] ?? LOOKS["dark"] as Look;
    const sf: SceneFrame = { frame, surfaceZ: bp.surfaceZ, pieces: instances, ghost: null, marks: this.marks(size), arrows: this.ribbons(size), look };
    try { scene.render(sf); } catch (error) { this.fail(error instanceof Error ? error.message : String(error)); return; }
    this.drawLabels(frame, bp, pp, size);
    if (again) this.request();
  }

  private marks(size: number): Mark[] {
    const out: Mark[] = [];
    const app = this.app;
    const side = app.viewer ?? 0;
    const add = (tile: number, kind: Mark["kind"], color: Rgba, width?: number, scale = 0.96): void => {
      const at = this.spot(tile);
      out.push({ x: at.x, y: at.y, size: scale, kind, color, ...(width !== undefined ? { width } : {}) });
    };
    for (const [tile, m] of this.model.marks()) {
      if (m.threat) add(tile, "hatch", [0.95, 0.28, 0.28, 0.30]);
      if (m.holder) add(tile, "glow", [1.0, 0.80, 0.30, 0.75]);
      if (m.reach) {
        if (m.enemy) { add(tile, "fill", [0.95, 0.30, 0.30, 0.30]); add(tile, "ring", [1.0, 0.40, 0.40, 1], 0.10); }
        else if (m.friend) add(tile, "ring", [1.0, 0.78, 0.30, 0.85], 0.07);
        else { add(tile, "fill", [0.30, 0.85, 0.50, 0.26]); add(tile, "dot", [0.35, 0.95, 0.60, 0.95]); }
        if (m.far) add(tile, "dash", [0.45, 0.85, 1.0, 1], 0.09);
      }
      if (m.dest) { add(tile, "fill", [SIDE_COLOR[side]?.[0] ?? 1, SIDE_COLOR[side]?.[1] ?? 1, SIDE_COLOR[side]?.[2] ?? 1, 0.20]); add(tile, "ring", SIDE_COLOR[side] ?? HINT, 0.09); }
      if (m.from) add(tile, "ring", [1.0, 0.86, 0.32, 1], 0.12);
    }
    if (this.hoverTile !== null && this.hoverTile >= 0 && app.canPlan) add(this.hoverTile, "fill", [1, 1, 1, 0.10]);
    if (this.focused && this.cursor >= 0) add(this.cursor, "ring", [1, 1, 1, 0.95], 0.06, 1);
    void size;
    return out;
  }

  private ribbons(size: number): Ribbon[] {
    const out: Ribbon[] = [];
    for (const a of this.model.arrows()) {
      const f = tileOf(size, a.from), t = tileOf(size, a.to);
      const p = tileCentre(size, f.row, f.col), q = tileCentre(size, t.row, t.col);
      const len = Math.hypot(q.x - p.x, q.y - p.y) || 1;
      const ux = (q.x - p.x) / len, uy = (q.y - p.y) / len;
      const failed = !!a.outcome && a.outcome !== "moved";
      const base = a.state === "revealed" ? HINT : SIDE_COLOR[a.side] ?? HINT;
      const alpha = a.state === "done" ? 0.55 : 0.95;
      const color: Rgba = failed ? [1.0, 0.35, 0.35, alpha] : [base[0], base[1], base[2], alpha];
      out.push({ from: [p.x + ux * 0.3, p.y + uy * 0.3], to: [q.x - ux * 0.3, q.y - uy * 0.3], width: a.state === "now" ? 0.11 : 0.08, head: 0.3, color, dashed: a.state === "revealed" || a.state === "planned" && failed });
    }
    return out;
  }

  /** The 2D layer over the picture: coordinates, slot numbers on the arrows, and the S / W / C badge on each piece. */
  private drawLabels(frame: Frame, bp: BoardPack, pp: PiecesPack, size: number): void {
    const ctx = this.labels.getContext("2d");
    if (!ctx) return;
    const w = this.width, hgt = this.height;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, w, hgt);
    const dark = this.app.boardStyle === "dark";
    const flip = this.flip;
    const z = bp.surfaceZ;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = "600 12px system-ui, sans-serif";
    ctx.fillStyle = dark ? "rgba(205,214,232,0.78)" : "rgba(50,52,60,0.85)";
    const edge = size / 2 + bp.frame * 0.55;
    for (let k = 0; k < size; k++) {
      const col = k, row = k;
      const x = col - (size - 1) / 2, y = (size - 1) / 2 - row;
      const nearY = flip ? edge : -edge;
      const leftX = flip ? edge : -edge;
      const a = project(frame, [x, nearY, z], w, hgt);
      if (a.visible) ctx.fillText(COLS[col] ?? "", a.x, a.y);
      const b = project(frame, [leftX, y, z], w, hgt);
      if (b.visible) ctx.fillText(String(row + 1), b.x, b.y);
    }
    // slot numbers at the middle of each arrow
    ctx.font = "700 11px system-ui, sans-serif";
    for (const a of this.model.arrows()) {
      const f = tileOf(size, a.from), t = tileOf(size, a.to);
      const p = tileCentre(size, f.row, f.col), q = tileCentre(size, t.row, t.col);
      const m = project(frame, [(p.x + q.x) / 2, (p.y + q.y) / 2, z + 0.03], w, hgt);
      if (!m.visible) continue;
      ctx.beginPath(); ctx.arc(m.x, m.y, 9, 0, Math.PI * 2);
      ctx.fillStyle = a.state === "revealed" ? "rgba(255,209,77,0.95)" : a.side === 0 ? "rgba(70,150,255,0.95)" : "rgba(240,240,245,0.95)";
      ctx.fill();
      ctx.fillStyle = a.side === 0 && a.state !== "revealed" ? "#fff" : "#10131a";
      ctx.fillText(String(a.slot + 1), m.x, m.y + 0.5);
    }
    // piece badges
    if (this.app.prefBool("piece_labels")) {
      ctx.font = "800 11px system-ui, sans-serif";
      for (const a of this.anims.values()) {
        if (a.alpha < 0.4) continue;
        const entry = pp.pieces[`${a.piece.kind}:${a.piece.side}`];
        const m = project(frame, [a.x, a.y, z + (entry?.top ?? pp.height) + a.lift + 0.04], w, hgt);
        if (!m.visible) continue;
        const strategos = a.piece.kind === "strategos";
        ctx.beginPath(); ctx.arc(m.x, m.y, 8.5, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(10,12,18,0.82)"; ctx.fill();
        ctx.lineWidth = 1.5; ctx.strokeStyle = strategos ? "#ffcf4d" : a.piece.side === 0 ? "#5aa8ff" : "#f2f2f6"; ctx.stroke();
        ctx.fillStyle = strategos ? "#ffcf4d" : "#fff";
        ctx.fillText(KIND_SYMBOL[a.piece.kind], m.x, m.y + 0.5);
      }
    }
  }

  // ------------------------------------------------------------------------------------------------------------------------------------ picking
  private ndc(e: { clientX: number; clientY: number }): { x: number; y: number } {
    const r = this.canvas.getBoundingClientRect();
    return { x: ((e.clientX - r.left) / Math.max(1, r.width)) * 2 - 1, y: 1 - ((e.clientY - r.top) / Math.max(1, r.height)) * 2 };
  }
  /** The piece, and the tile, under the pointer. */
  private pick(e: { clientX: number; clientY: number }): { piece: Piece | null; tile: number | null; at: { x: number; y: number } | null } {
    const frame = this.frame, bp = this.boardPack, pp = this.piecesPack;
    if (!frame || !bp || !pp) return { piece: null, tile: null, at: null };
    const n = this.ndc(e);
    const ray = boardRay(frame, n.x, n.y);
    if (!ray) return { piece: null, tile: null, at: null };
    let best: { t: number; piece: Piece } | null = null;
    for (const a of this.anims.values()) {
      if (a.alpha < 0.5) continue;
      const top = pp.pieces[`${a.piece.kind}:${a.piece.side}`]?.top ?? pp.height;
      const t = hitCylinder(ray, a.x, a.y, pp.radius * 1.05, bp.surfaceZ, bp.surfaceZ + a.lift + top);
      if (t !== null && (!best || t < best.t)) best = { t, piece: a.piece };
    }
    const at = hitSurface(ray, bp.surfaceZ);
    if (best) return { piece: best.piece, tile: best.piece.tile >= 0 ? best.piece.tile : null, at };
    const cell = at ? tileAt(this.app.size, at.x, at.y) : null;
    return { piece: null, tile: cell ? indexOf(this.app.size, cell.row, cell.col) : null, at };
  }

  private down(e: PointerEvent): void {
    this.canvas.focus({ preventScroll: true });
    const pick = this.pick(e);
    const own = e.button === 0 && !!pick.piece && this.model.mine(pick.piece) && this.app.canInteract;
    this.press = { pointerId: e.pointerId, x: e.clientX, y: e.clientY, button: e.button, piece: own ? pick.piece : null, tile: pick.tile, moved: false, mode: e.button === 1 || e.button === 2 ? "orbit" : own ? "piece" : "press" };
    this.canvas.setPointerCapture(e.pointerId);
    e.preventDefault();
  }

  private move(e: PointerEvent): void {
    const p = this.press;
    if (!p || p.pointerId !== e.pointerId) {
      const pick = this.pick(e);
      const id = pick.piece && this.model.mine(pick.piece) ? pick.piece.id : null;
      if (pick.tile !== this.hoverTile || id !== this.hoverId) { this.hoverTile = pick.tile; this.hoverId = id; this.canvas.classList.toggle("pick", id !== null && this.app.canInteract); this.request(); }
      return;
    }
    const dx = e.clientX - p.x, dy = e.clientY - p.y;
    if (!p.moved && Math.hypot(dx, dy) > 6) {
      p.moved = true;
      if (p.mode === "press") p.mode = "orbit";
      if (p.mode === "piece" && p.piece) { this.app.selected = p.piece.id; this.app.changed(); }
    }
    if (!p.moved) return;
    if (p.mode === "orbit") {
      this.view = clampView({ ...this.view, yaw: this.view.yaw - dx * 0.006, pitch: this.view.pitch + dy * 0.005 });
      p.x = e.clientX; p.y = e.clientY;
      this.canvas.classList.add("turning");
    } else if (p.mode === "piece" && p.piece) {
      const at = this.pick(e).at;
      this.ghost = at ? { x: at.x, y: at.y, piece: p.piece } : null;
      const tile = at ? tileAt(this.app.size, at.x, at.y) : null;
      this.hoverTile = tile ? indexOf(this.app.size, tile.row, tile.col) : null;
    }
    this.request();
  }

  private up(e: PointerEvent): void {
    const p = this.press;
    if (!p || p.pointerId !== e.pointerId) return;
    this.press = null;
    this.ghost = null;
    this.canvas.classList.remove("turning");
    if (this.canvas.hasPointerCapture(e.pointerId)) this.canvas.releasePointerCapture(e.pointerId);
    const pick = this.pick(e);
    if (p.mode === "piece" && p.moved && p.piece) {
      if (pick.tile !== null && !(pick.piece && pick.piece.id !== p.piece.id && pick.piece.side === p.piece.side && false)) {
        const at = pick.at ? tileAt(this.app.size, pick.at.x, pick.at.y) : null;
        const tile = at ? indexOf(this.app.size, at.row, at.col) : pick.tile;
        this.model.drop(p.piece.id, tile);
      } else { this.app.selected = null; this.app.changed(); }
    } else if (!p.moved && p.button === 0) {
      if (pick.tile !== null) { this.cursor = pick.tile; this.model.tileClick(pick.tile); }
      else if (this.app.selected) { this.app.selected = null; this.app.changed(); }
    } else if (!p.moved && p.button === 2 && pick.tile !== null) this.model.unplan(pick.tile);
    this.request();
  }

  // ------------------------------------------------------------------------------------------------------------------------------------ keyboard
  private centreTile(): number { const n = this.app.size; return indexOf(n, Math.floor(n / 2), Math.floor(n / 2)); }
  private say(): void { if (this.cursor >= 0) this.live.textContent = this.model.words(this.cursor, this.model.marks().get(this.cursor)); }
  private key(e: KeyboardEvent): void {
    const n = this.app.size;
    if (this.cursor < 0) this.cursor = this.centreTile();
    const up = this.flip ? 1 : -1, right = this.flip ? -1 : 1;
    const delta: Record<string, [number, number]> = { ArrowUp: [up, 0], ArrowDown: [-up, 0], ArrowRight: [0, right], ArrowLeft: [0, -right] };
    const d = delta[e.key];
    if (d) {
      e.preventDefault();
      const t = tileOf(n, this.cursor);
      this.cursor = indexOf(n, Math.min(n - 1, Math.max(0, t.row + d[0])), Math.min(n - 1, Math.max(0, t.col + d[1])));
      this.say(); this.request();
    } else if (e.key === "Enter" || e.key === " ") { e.preventDefault(); this.model.tileClick(this.cursor); this.say(); }
    else if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); this.model.unplan(this.cursor); }
    else if (e.key === "+" || e.key === "=") this.zoom(0.9);
    else if (e.key === "-") this.zoom(1.1);
    else if (e.key === "0") this.resetView();
    void tileName;
  }

  dispose(): void {
    cancelAnimationFrame(this.raf);
    this.observer?.disconnect();
    this.scene?.dispose();
    this.scene = null;
  }
}
