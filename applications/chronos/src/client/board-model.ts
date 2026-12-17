/** What every view of the board shares: which pieces are shown, the arrows for planned and revealed moves, the tile highlights for the selection, and what a click,
 *  a drag or a right-click does. The flat board (``board.ts``) and the 3D board (``board3d.ts``) only draw this and forward the person's pointer to it, so the two
 *  behave the same way. Tiles and positions are the server's own (row 0 is Player 1's home row); turning the board for the person is the view's business. */
import type { App } from "./app.js";
import { KIND_LABEL, OTHER, coreModifier, indexOf, pieceIndex, piecesFrom, reachOf, replay, tileName } from "./logic.js";
import type { Piece, PlanMove, Side } from "./types.js";

export interface Arrow { side: Side; from: number; to: number; slot: number; state: "planned" | "revealed" | "now" | "done"; outcome?: string }

/** How one tile is to be marked. */
export interface TileMarks {
  reach: boolean; enemy: boolean; friend: boolean; far: boolean;
  dest: number;                                          // the slot (1-based) of the planned move that ends here, 0 for none
  threat: boolean; from: boolean; holder: boolean;
}

export class BoardModel {
  tiles: Map<number, Piece> = new Map();

  constructor(private readonly app: App) {
    document.addEventListener("keydown", (event) => { if (event.key === "Escape" && this.app.selected) { this.app.selected = null; this.app.changed(); } });
  }

  // ------------------------------------------------------------------------------------------------------------------------------------ what is shown
  /** Positions on screen: a turn being played back, a past turn being reviewed, or the live board. */
  shownPieces(): Piece[] {
    const app = this.app;
    const m = app.match;
    if (!m) return [];
    if (m.phase === "deployment") return m.board.pieces.map((p) => {
      const placement = app.formationPieces.find((f) => f.piece === p.id);
      const mine = p.side === m.viewer;                                   // the army being chosen is shown for the viewer's pieces only; the other side is hidden
      return placement ? { ...p, kind: mine ? app.deploymentKind(p) : p.kind, tile: indexOf(app.size, placement.to[0], placement.to[1]) } : mine ? { ...p, kind: app.deploymentKind(p) } : p;
    });
    if (app.playback) return piecesFrom(m, app.playback.frames[app.playback.frame] ?? app.playback.record.before);
    if (app.reviewing !== null) { const rec = app.history[app.reviewing]; if (rec) return piecesFrom(m, rec.after); }
    return m.board.pieces;
  }

  /** Re-read what is shown; call before drawing. */
  sync(): Piece[] {
    const shown = this.shownPieces();
    this.tiles = new Map(shown.filter((p) => p.tile >= 0).map((p) => [p.tile, p]));
    return shown;
  }

  arrows(): Arrow[] {
    const app = this.app;
    const m = app.match;
    if (!m) return [];
    const size = m.rules.size;
    const out: Arrow[] = [];
    const toTile = (mv: PlanMove): number => indexOf(size, mv.to[0], mv.to[1]);
    if (app.canPlan && app.viewer !== null) {
      const own = m.board.pieces;
      app.draft.moves.forEach((mv, i) => { const p = own.find((q) => q.id === mv.piece); if (p) out.push({ side: app.viewer as Side, from: p.tile, to: toTile(mv), slot: i, state: "planned" }); });
      if (app.advice && app.prefBool("show_reasoning") && app.draft.length === 0) {
        app.advice.plan.forEach((mv, i) => { const p = own.find((q) => q.id === mv.piece); if (p) out.push({ side: app.viewer as Side, from: p.tile, to: toTile(mv), slot: i, state: "revealed" }); });
      }
      return out;
    }
    const record = app.playback?.record ?? (app.reviewing !== null ? app.history[app.reviewing] : app.lastRecord);
    if (!record) return out;
    const upto = app.playback ? app.playback.frame : record.slots.length;
    const frames = replay(record);
    record.slots.forEach((slot, k) => {
      for (const mv of slot.moves) {
        if (mv.outcome === "delay") continue;
        const from = mv.from ?? frames[k]?.[pieceIndex(mv.piece, app.match?.rules.capacity ?? 9)] ?? -1;
        if (from < 0) continue;
        out.push({ side: mv.side, from, to: mv.to, slot: k, outcome: mv.outcome, state: k + 1 === upto && app.playback ? "now" : k < upto ? "done" : "planned" });
      }
    });
    return out.filter((a) => a.state !== "planned" || !app.playback);
  }

  // ------------------------------------------------------------------------------------------------------------------------------------ interaction
  mine(piece: Piece | undefined): piece is Piece { return !!piece && this.app.viewer !== null && piece.side === this.app.viewer; }
  selectedPiece(): Piece | undefined { return this.app.selected ? [...this.tiles.values()].find((p) => p.id === this.app.selected) : undefined; }
  /** The tiles the selected piece can be sent to, each with the tiles a longer move crosses (empty for a one-tile move). */
  reachSet(): Map<number, number[]> {
    const sel = this.selectedPiece();
    const out = new Map<number, number[]>();
    if (!sel || sel.tile < 0) return out;
    if (this.app.canDeploy) { for (const tile of this.app.formationCatalog?.zone ?? []) out.set(tile, []); return out; }
    for (const r of reachOf(this.app.size, sel.kind, sel.tile)) out.set(r.to, r.crossed);
    return out;
  }
  droppable(tile: number): boolean { return this.app.canInteract && this.reachSet().has(tile); }
  /** A piece let go on a tile: planned if it can go there, otherwise the selection is dropped. */
  drop(id: string, tile: number): void {
    this.app.selected = id;
    if (!this.droppable(tile)) { this.app.selected = null; this.app.changed(); return; }
    this.commit(id, tile);
  }
  commit(id: string, tile: number): void {
    if (this.app.canDeploy) { this.app.repositionFormation(id, tile); return; }
    if (!this.app.draft.set(id, tile)) { this.app.fail(new Error(`A plan has at most ${this.app.match?.rules.movesPerTurn ?? this.app.boot.rules.movesPerTurn} moves. Remove one first.`)); return; }
    this.app.selected = null;
    this.app.changed();
  }
  /** Pick the piece on a tile as the one to move, or send the selected piece there. */
  tileClick(tile: number): void {
    const app = this.app;
    if (!app.canInteract) return;
    const occupant = this.tiles.get(tile);
    if (app.selected && this.reachSet().has(tile)) { this.commit(app.selected, tile); return; }
    if (app.canDeploy && app.selected) { app.fail(new Error("Choose a tile in the highlighted home rank.")); return; }
    if (this.mine(occupant)) { app.selected = app.selected === occupant.id ? null : occupant.id; app.changed(); return; }
    if (app.selected) { app.selected = null; app.changed(); }
  }
  /** Take back the planned move of the piece on a tile. */
  unplan(tile: number): void {
    const occupant = this.tiles.get(tile);
    if (this.app.canPlan && this.mine(occupant) && this.app.draft.has(occupant.id)) { this.app.draft.remove(occupant.id); this.app.changed(); }
  }

  // ------------------------------------------------------------------------------------------------------------------------------------ marks
  /** The marks for every tile that has one, from the selection, the plan and (when asked for) the tiles the enemy threatens. */
  marks(): Map<number, TileMarks> {
    const app = this.app;
    const out = new Map<number, TileMarks>();
    const at = (tile: number): TileMarks => {
      let m = out.get(tile);
      if (!m) { m = { reach: false, enemy: false, friend: false, far: false, dest: 0, threat: false, from: false, holder: false }; out.set(tile, m); }
      return m;
    };
    const reach = app.canDeploy ? new Map((app.formationCatalog?.zone ?? []).map((tile): [number, number[]] => [tile, []])) : app.canPlan ? this.reachSet() : new Map<number, number[]>();
    for (const [tile, crossed] of reach) {
      const occupant = this.tiles.get(tile);
      const enemy = !!occupant && app.viewer !== null && occupant.side !== app.viewer;
      const m = at(tile);
      m.reach = true;
      m.enemy = enemy;
      m.friend = !!occupant && !enemy;
      m.far = crossed.length > 0;
    }
    if (app.canPlan) app.draft.moves.forEach((mv, i) => { if (mv.action !== "delay") at(indexOf(app.size, mv.to[0], mv.to[1])).dest = i + 1; });
    if (app.prefBool("show_threats") && app.viewer !== null) {
      for (const p of this.tiles.values()) if (p.side === OTHER(app.viewer)) for (const r of reachOf(app.size, p.kind, p.tile)) at(r.to).threat = true;
    }
    const sel = this.selectedPiece();
    if (sel) at(sel.tile).from = true;
    const m = app.match;
    if (m && m.board.centreHolder !== null && !app.playback && app.reviewing === null) at(indexOf(app.size, Math.floor(app.size / 2), Math.floor(app.size / 2))).holder = true;
    return out;
  }

  /** What a screen reader hears for a tile. */
  words(tile: number, marks?: TileMarks): string {
    const app = this.app;
    const mod = coreModifier(app.size, tile);
    const occupant = this.tiles.get(tile);
    const words = [tileName(app.size, tile), mod === 2 ? "centre of the core, worth double" : mod === 1 ? "core" : ""];
    if (occupant) words.push(`${app.viewer !== null && occupant.side === app.viewer ? "your" : "enemy"} ${KIND_LABEL[occupant.kind]} ${occupant.id}`);
    if (marks?.dest) words.push(`planned move ${marks.dest}`);
    if (marks?.reach) words.push("reachable");
    return words.filter(Boolean).join(", ");
  }
}
