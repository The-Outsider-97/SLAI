/** The flat board: tiles, pieces, planned and revealed moves as arrows, and the controls for planning (click a piece then a tile, or drag a piece onto a tile).
 *  The person always sits at the bottom: playing Player 1 turns the board half a turn. What is shown and what a click does live in ``board-model.ts``, which the 3D
 *  board shares; nothing here decides anything, and the server re-checks every plan. */
import { h, s } from "../../../tools/web/src/dom.js";
import type { App } from "./app.js";
import type { Arrow, BoardModel } from "./board-model.js";
import { KINDS, KIND_SYMBOL, coreModifier, indexOf, tileOf, viewFlip } from "./logic.js";
import type { Piece } from "./types.js";

const COLS = "ABCDEFGHIJKLMNO";

export class Board {
  readonly el: HTMLElement;
  private readonly grid: HTMLElement;
  private readonly units: HTMLElement;
  private readonly overlay: SVGSVGElement;
  private readonly top: HTMLElement;
  private readonly bottom: HTMLElement;
  private readonly left: HTMLElement;
  private readonly right: HTMLElement;
  private cells: HTMLButtonElement[] = [];
  private pieces = new Map<string, HTMLElement>();
  private builtSize = 0;
  private builtFlip = false;
  private focusAt = 0;

  constructor(private readonly app: App, private readonly model: BoardModel) {
    this.top = h("div", { class: "coords coords-top", attrs: { "aria-hidden": "true" } });
    this.bottom = h("div", { class: "coords coords-bottom", attrs: { "aria-hidden": "true" } });
    this.left = h("div", { class: "coords coords-left", attrs: { "aria-hidden": "true" } });
    this.right = h("div", { class: "coords coords-right", attrs: { "aria-hidden": "true" } });
    this.grid = h("div", { class: "grid", attrs: { role: "grid", "aria-label": "Board" } });
    this.units = h("div", { class: "units" });
    this.overlay = s("svg", { class: "overlay", attrs: { "aria-hidden": "true", preserveAspectRatio: "none" } });
    const frame = h("div", { class: "board-inner" }, this.grid, this.overlay, this.units);
    this.el = h("div", { class: "board-wrap" }, this.top, this.bottom, this.left, this.right, frame);
  }

  private get flip(): boolean { return viewFlip(this.app.viewer); }
  private display(index: number): { row: number; col: number } {
    const size = this.app.size;
    const { row, col } = tileOf(size, index);
    return this.flip ? { row: size - 1 - row, col: size - 1 - col } : { row, col };
  }
  private fromDisplay(row: number, col: number): number {
    const size = this.app.size;
    return this.flip ? indexOf(size, size - 1 - row, size - 1 - col) : indexOf(size, row, col);
  }

  // ------------------------------------------------------------------------------------------------------------------------------------ building
  private build(): void {
    const size = this.app.size;
    const model = this.model;
    this.builtSize = size;
    this.builtFlip = this.flip;
    this.cells = [];
    this.pieces.clear();
    this.units.replaceChildren();
    this.grid.replaceChildren();
    this.el.style.setProperty("--n", String(size));
    this.overlay.setAttribute("viewBox", `0 0 ${size} ${size}`);
    this.overlay.replaceChildren(s("defs", {}, ...["p0", "p1", "hint"].map((k) => s("marker", { attrs: { id: `head-${k}`, viewBox: "0 0 6 6", refX: 5, refY: 3, markerWidth: 4, markerHeight: 4, orient: "auto-start-reverse" } }, s("path", { class: `head ${k}`, attrs: { d: "M0 0 L6 3 L0 6 z" } })))));
    for (let r = 0; r < size; r++) {
      const row = h("div", { class: "row-of-cells", attrs: { role: "row" } });
      for (let c = 0; c < size; c++) {
        const tile = this.fromDisplay(r, c);
        const mod = coreModifier(size, tile);
        const homeRow = tileOf(size, tile).row;
        const rows = this.app.match?.rules.deploymentRows ?? 1;
        const home = homeRow < rows ? " home-0" : homeRow >= size - rows ? " home-1" : "";
        const cell: HTMLButtonElement = h("button", {
          class: `cell${(r + c) % 2 ? " alt" : ""}${mod ? " core" : ""}${mod === 2 ? " centre" : ""}${home}`, type: "button", tabIndex: -1,
          attrs: { role: "gridcell" }, data: { tile: String(tile) },
          on: {
            click: () => model.tileClick(tile),
            keydown: (event) => this.keyNav(event, r, c),
            focus: () => { this.focusAt = r * size + c; },
            dragover: (event) => { if (model.droppable(tile)) event.preventDefault(); },
            drop: (event) => { event.preventDefault(); const id = event.dataTransfer?.getData("text/plain"); if (id) model.drop(id, tile); },
            contextmenu: (event) => { event.preventDefault(); model.unplan(tile); },
          },
        });
        row.appendChild(cell);
        this.cells.push(cell);
      }
      this.grid.appendChild(row);
    }
    this.cells[this.focusAt < this.cells.length ? this.focusAt : 0]?.setAttribute("tabindex", "0");
    const letters = (flip: boolean): string[] => Array.from({ length: size }, (_, k) => COLS[flip ? size - 1 - k : k] ?? "");
    const numbers = (flip: boolean): string[] => Array.from({ length: size }, (_, k) => String(flip ? size - k : k + 1));
    for (const el of [this.top, this.bottom]) el.replaceChildren(...letters(this.flip).map((t) => h("span", { text: t })));
    for (const el of [this.left, this.right]) el.replaceChildren(...numbers(this.flip).map((t) => h("span", { text: t })));
  }

  private pieceEl(piece: Piece): HTMLElement {
    let el = this.pieces.get(piece.id);
    if (el) return el;
    const model = this.model;
    const dot = h("span", { class: "dot", text: KIND_SYMBOL[piece.kind] });
    el = h("div", {
      class: `piece p${piece.side} ${piece.kind}`, data: { id: piece.id },
      on: {
        click: (event) => { event.stopPropagation(); const at = model.tiles.size ? [...model.tiles.entries()].find(([, p]) => p.id === piece.id)?.[0] : undefined; if (at !== undefined) model.tileClick(at); },
        dragstart: (event) => {
          if (!this.app.canInteract || this.app.viewer !== piece.side) { event.preventDefault(); return; }
          event.dataTransfer?.setData("text/plain", piece.id);
          if (event.dataTransfer) event.dataTransfer.effectAllowed = "move";
          this.app.selected = piece.id;
          this.refreshCells();
        },
        dragend: () => { this.refreshCells(); },
        contextmenu: (event) => { event.preventDefault(); this.app.draft.remove(piece.id); this.app.changed(); },
      },
    }, h("span", { class: "ring" }, dot));
    this.units.appendChild(el);
    this.pieces.set(piece.id, el);
    return el;
  }

  private keyNav(event: KeyboardEvent, r: number, c: number): void {
    const size = this.app.size;
    const move: Record<string, [number, number]> = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] };
    const delta = move[event.key];
    if (delta) {
      event.preventDefault();
      const nr = Math.min(size - 1, Math.max(0, r + delta[0]));
      const nc = Math.min(size - 1, Math.max(0, c + delta[1]));
      const next = this.cells[nr * size + nc];
      if (next) { this.cells[this.focusAt]?.setAttribute("tabindex", "-1"); next.setAttribute("tabindex", "0"); next.focus(); }
    } else if (event.key === "Delete" || event.key === "Backspace") this.model.unplan(this.fromDisplay(r, c));
  }

  // ------------------------------------------------------------------------------------------------------------------------------------ drawing
  /** Everything that depends on the current selection (tile highlights), cheap enough to call on its own. */
  private refreshCells(): void {
    const marks = this.model.marks();
    for (const cell of this.cells) {
      const tile = Number(cell.dataset["tile"]);
      const m = marks.get(tile);
      cell.classList.toggle("reach", !!m?.reach);
      cell.classList.toggle("reach-enemy", !!m?.reach && !!m.enemy);
      cell.classList.toggle("reach-friend", !!m?.reach && !!m.friend);
      cell.classList.toggle("reach-far", !!m?.reach && !!m.far);
      cell.classList.toggle("dest", !!m?.dest);
      cell.classList.toggle("threat", !!m?.threat);
      cell.classList.toggle("from", !!m?.from);
      cell.classList.toggle("holder", !!m?.holder);
      if (m?.dest) cell.dataset["slot"] = String(m.dest); else delete cell.dataset["slot"];
      cell.setAttribute("aria-label", this.model.words(tile, m));
    }
  }

  update(): void {
    const app = this.app;
    if (!app.match) { this.el.classList.add("empty"); return; }
    this.el.classList.remove("empty");
    if (this.builtSize !== app.size || this.builtFlip !== this.flip) this.build();
    const shown = this.model.sync();
    const selecting = app.canInteract;
    for (const piece of shown) {
      const el = this.pieceEl(piece);
      const gone = piece.tile < 0;
      el.classList.toggle("gone", gone);
      if (!gone) {
        const { row, col } = this.display(piece.tile);
        el.style.setProperty("--r", String(row));
        el.style.setProperty("--c", String(col));
      }
      if (el.dataset["kind"] !== piece.kind) {                                            // an army being chosen changes what a piece is
        el.classList.remove(...KINDS);
        el.classList.add(piece.kind);
        el.dataset["kind"] = piece.kind;
        const dot = el.querySelector(".dot");
        if (dot) dot.textContent = KIND_SYMBOL[piece.kind];
      }
      const own = app.viewer !== null && piece.side === app.viewer;
      const planned = own && app.canPlan && app.draft.has(piece.id);
      el.classList.toggle("own", own);
      el.classList.toggle("selected", app.selected === piece.id);
      el.classList.toggle("planned", planned);
      el.draggable = selecting && own && !gone;
      el.classList.toggle("pickable", selecting && own && !gone);
      el.setAttribute("aria-hidden", "true");
    }
    this.refreshCells();
    this.drawArrows(this.model.arrows());
  }

  private drawArrows(arrows: Arrow[]): void {
    const defs = this.overlay.querySelector("defs");
    this.overlay.replaceChildren(...(defs ? [defs] : []));
    for (const a of arrows) {
      const f = this.display(a.from);
      const t = this.display(a.to);
      const x1 = f.col + 0.5, y1 = f.row + 0.5, x2 = t.col + 0.5, y2 = t.row + 0.5;
      const len = Math.hypot(x2 - x1, y2 - y1) || 1;
      const sx = x1 + ((x2 - x1) / len) * 0.3, sy = y1 + ((y2 - y1) / len) * 0.3;
      const ex = x2 - ((x2 - x1) / len) * 0.3, ey = y2 - ((y2 - y1) / len) * 0.3;
      const kind = a.state === "revealed" ? "hint" : `p${a.side}`;
      const failed = a.outcome && a.outcome !== "moved";
      this.overlay.appendChild(s("line", { class: `arrow ${kind} ${a.state}${failed ? " failed" : ""}`, attrs: { x1: sx, y1: sy, x2: ex, y2: ey, "marker-end": `url(#head-${kind})` } }));
      const label = s("text", { class: `slot-label ${kind}`, attrs: { x: (x1 + x2) / 2, y: (y1 + y2) / 2 + 0.1, "text-anchor": "middle" } });
      label.textContent = String(a.slot + 1);
      this.overlay.appendChild(label);
    }
  }
}
