/** The client's state and what can be done to it. Components (board, timeline, panels, dialogs) read it and call these methods; nothing else talks to the server.
 *  The server is the authority on the game: this keeps what it sent, plays resolved turns back slot by slot, and never holds a plan that is not the person's own. */
import { toast } from "../../../tools/web/src/ui.js";
import { api, ApiError, type NewGame } from "./api.js";
import { PlanDraft, armyKindOf, formationProblem, rematchOf, repositionDeployment, replay, type Positions } from "./logic.js";
import type { BoardStyle } from "./model3d.js";
import type { Advice, Army, Bootstrap, Decision, FormationCatalog, MatchSummary, MatchView, Played, PlanMove, Piece, Prefs, Scoreboard, Side, SlaiStatus, TurnRecord, Kind } from "./types.js";

export type Tab = "slai" | "log" | "scoreboard" | "games" | "settings";

/** A resolved turn being shown: ``frames[0]`` is the start, ``frames[k]`` the position after slot k. */
export interface Playback { record: TurnRecord; frames: Positions[]; frame: number }

export class App {
  boot!: Bootstrap;
  prefs!: Prefs;
  match: MatchView | null = null;
  history: TurnRecord[] = [];
  decisions: Decision[] = [];
  draft = new PlanDraft(9, 5);
  selected: string | null = null;
  formationCatalog: FormationCatalog | null = null;
  formationPieces: PlanMove[] = [];
  formationKey = "classic";
  formationName = "";
  formationPrevious: string | undefined;
  /** The army being deployed: Scouts and Cavalry (the rest are Wardens and the Strategos). Chosen with the formation, committed with it, and remembered for the next game. */
  armyScouts = 6;
  armyCavalry = 0;
  busy = false;
  playback: Playback | null = null;
  reviewing: number | null = null;                 // index into history of a past turn being looked at, null for the live position
  advice: Advice | null = null;
  slai: SlaiStatus | null = null;
  games: { matches: MatchSummary[]; scoreboard: Scoreboard } | null = null;
  tab: Tab = "slai";
  autoplay = false;
  sidebarHidden = false;
  private queue: TurnRecord[] = [];
  private timer: number | undefined;
  private idle: Array<() => void> = [];
  private listeners = new Set<() => void>();
  private gameOverShownFor: string | null = null;
  onChoiceNeeded: () => void = () => undefined;
  onGameOver: () => void = () => undefined;

  // ---------------------------------------------------------------------------------------------------------------------------- change notification
  subscribe(fn: () => void): () => void { this.listeners.add(fn); return () => { this.listeners.delete(fn); }; }
  changed(): void { for (const fn of [...this.listeners]) fn(); }

  // ---------------------------------------------------------------------------------------------------------------------------- derived
  get viewer(): Side | null { return this.match?.viewer ?? null; }
  get size(): number { return this.match?.rules.size ?? this.prefs.size; }
  get human(): boolean { return this.viewer !== null; }
  get over(): boolean { return this.match?.phase === "over"; }
  get playing(): boolean { return this.playback !== null; }
  get planning(): boolean { return !!this.match && this.match.phase === "planning" && this.human && !this.over; }
  get myPlanSent(): boolean { return this.viewer !== null && !!this.match?.planned[this.viewer]; }
  get canPlan(): boolean { return this.planning && !this.busy && !this.playing && !this.myPlanSent && this.reviewing === null; }
  get canDeploy(): boolean { return this.match?.phase === "deployment" && this.viewer !== null && !this.busy && !this.match.deployment?.confirmed[this.viewer]; }
  get canInteract(): boolean { return this.canPlan || this.canDeploy; }
  get deploymentProblem(): string | null {
    return this.viewer === null || !this.formationCatalog ? "Loading the deployment editor…" : formationProblem(this.formationPieces, this.formationCatalog.zone, this.size, this.viewer);
  }
  get lastRecord(): TurnRecord | null { return this.history[this.history.length - 1] ?? null; }
  get shownRecord(): TurnRecord | null { return this.reviewing !== null ? this.history[this.reviewing] ?? null : this.playback?.record ?? this.lastRecord; }
  get reveal(): boolean { return this.reviewing !== null || this.playback !== null || !this.canPlan; }
  /** Whether this browser can draw the 3D board at all (WebGL 2), checked once. */
  readonly webgl: boolean = (() => { try { return !!document.createElement("canvas").getContext("webgl2"); } catch { return false; } })();
  /** Set when the 3D board failed to start or lost its graphics; the flat board is shown until the page is reloaded. */
  view3dFailed: string | null = null;
  /** Which board is shown: the flat one, or the tilted 3D one when the person chose it and it works here. */
  get view(): "2d" | "3d" { return this.prefs.view === "3d" && this.webgl && !this.view3dFailed && this.boot.models?.available !== false ? "3d" : "2d"; }
  get boardStyle(): BoardStyle { return this.prefs.board_style === "rulebook" ? "rulebook" : "dark"; }
  async setView(view: "2d" | "3d"): Promise<void> {
    if (view === "3d") {
      if (!this.webgl) { this.fail(new Error("This browser cannot draw the 3D board (it needs WebGL 2).")); return; }
      this.view3dFailed = null;
    }
    await this.savePrefs({ view });
  }
  async setBoardStyle(style: BoardStyle): Promise<void> { await this.savePrefs({ board_style: style }); }
  prefBool(key: string): boolean { return this.prefs[key] === true; }
  prefNum(key: string, fallback: number): number { const v = this.prefs[key]; return typeof v === "number" ? v : fallback; }
  /** Turns are played back slot by slot unless the person asked for reduced motion (here, or in the system). */
  get animate(): boolean { return this.prefs.motion !== "reduce" && !window.matchMedia("(prefers-reduced-motion: reduce)").matches; }

  // ---------------------------------------------------------------------------------------------------------------------------- loading
  async load(boot: Bootstrap): Promise<void> {
    this.boot = boot;
    this.prefs = boot.prefs;
    const cur = await api.current();
    if (cur.match) this.adopt(cur.match);
    void this.refreshSlai();
    void this.refreshGames();
  }

  adopt(match: MatchView): void {
    this.stopPlayback(false);
    this.autoplay = false;
    this.match = match;
    this.history = match.history.slice();
    this.decisions = match.decisions.slice();
    this.draft = new PlanDraft(match.rules.size, match.rules.movesPerTurn, match.rules.tacticalDelays ? match.rules.maxDelays ?? 1 : 0);
    this.formationCatalog = null;
    this.formationPieces = match.board.pieces.filter((p) => p.side === match.viewer && p.tile >= 0).map((p) => ({ piece: p.id, to: [Math.floor(p.tile / match.rules.size), p.tile % match.rules.size] }));
    this.formationKey = "classic";
    this.formationPrevious = undefined;
    if (!match.rules.cavalry) this.armyCavalry = 0;                      // the Cavalry of a previous match is not carried into one without it
    if (match.phase === "deployment" && match.viewer !== null) void this.loadFormationEditor(match.id);
    this.selected = null;
    this.advice = null;
    this.reviewing = null;
    this.gameOverShownFor = match.phase === "over" ? match.id : null;
    this.changed();
    if (match.phase === "choice") this.afterPlayback();
  }

  /** Merge what a played turn sent back. A turn that paused for the secret choice is *extended* later (same turn number, more slots, then its choices), so
   *  records are matched by turn: a new one is added whole, a known one is replaced and only its new slots are played back. */
  absorb(played: Played): void {
    const view = played.match;
    const fresh: TurnRecord[] = [];
    for (const rec of view.history) {
      const at = this.history.findIndex((r) => r.turn === rec.turn);
      if (at < 0) { this.history.push(rec); fresh.push(rec); continue; }
      const old = this.history[at];
      this.history[at] = rec;
      if (old && rec.slots.length > old.slots.length) {
        const frames = replay(old);
        fresh.push({ ...rec, before: frames[frames.length - 1] ?? old.before, slots: rec.slots.slice(old.slots.length) });
      }
    }
    const have = new Set(this.decisions.map((d) => `${d.turn}/${d.side}/${d.kind ?? "plan"}`));
    for (const d of view.decisions) if (!have.has(`${d.turn}/${d.side}/${d.kind ?? "plan"}`)) this.decisions.push(d);
    this.match = view;
    this.draft = new PlanDraft(view.rules.size, view.rules.movesPerTurn, view.rules.tacticalDelays ? view.rules.maxDelays ?? 1 : 0);
    this.selected = null;
    this.advice = null;
    this.reviewing = null;
    this.queue.push(...fresh);
    this.nextPlayback();
    this.changed();
    void this.refreshSlai();
  }

  async refreshSlai(): Promise<void> {
    try { this.slai = await api.slai(); this.changed(); } catch { /* the panel says it is unavailable */ }
  }
  async refreshGames(): Promise<void> {
    try { this.games = await api.matches(); this.changed(); } catch { /* listed again on the next change */ }
  }

  // ---------------------------------------------------------------------------------------------------------------------------- playback
  private nextPlayback(): void {
    const record = this.queue.shift();
    if (!record) { this.playback = null; this.afterPlayback(); this.changed(); return; }
    const frames = replay(record);
    if (!this.animate || frames.length < 2) { this.playback = null; this.nextPlayback(); return; }
    this.playback = { record, frames, frame: 0 };
    this.schedule();
  }
  private schedule(): void {
    window.clearTimeout(this.timer);
    this.timer = window.setTimeout(() => {
      const pb = this.playback;
      if (!pb) return;
      if (pb.frame < pb.frames.length - 1) { pb.frame += 1; this.changed(); this.schedule(); }
      else this.timer = window.setTimeout(() => this.nextPlayback(), Math.min(500, this.prefNum("playback_ms", 650)));
    }, this.prefNum("playback_ms", 650));
  }
  /** Skip to the end of whatever is being played back. */
  skipPlayback(): void { this.stopPlayback(true); }
  private stopPlayback(settle: boolean): void {
    window.clearTimeout(this.timer);
    this.playback = null;
    this.queue = [];
    if (settle) { this.afterPlayback(); this.changed(); }
  }
  /** Resolves when nothing is being played back (used by auto-play to wait for the board). */
  whenIdle(): Promise<void> { return this.playback || this.queue.length ? new Promise((resolve) => { this.idle.push(resolve); }) : Promise.resolve(); }
  private afterPlayback(): void {
    for (const fn of this.idle.splice(0)) fn();
    const m = this.match;
    if (!m) return;
    if (m.phase === "over" && this.gameOverShownFor !== m.id) { this.gameOverShownFor = m.id; void this.refreshGames(); this.onGameOver(); }
    else if (m.phase === "choice" && this.viewer !== null && m.needsChoice[this.viewer]) this.onChoiceNeeded();
  }

  // ---------------------------------------------------------------------------------------------------------------------------- actions
  private async loadFormationEditor(id: string): Promise<void> {
    try {
      const catalog = await api.formations(id);
      if (this.match?.id !== id || this.match.phase !== "deployment") return;
      this.formationCatalog = catalog;
      if (!this.army) { [this.armyScouts, this.armyCavalry] = this.boot.rules.classicArmy ?? [this.boot.rules.classicScouts ?? 6, 0]; }   // an army this board cannot field
      const preset = this.army?.predefined.find((p) => p.key === this.formationKey);               // the remembered army starts in the formation shown
      if (preset) this.formationPieces = preset.pieces.map((p) => ({ ...p, to: [...p.to] }));
      this.changed();
    }
    catch (error) { this.fail(error); }
  }
  /** The army being deployed, with the kind of each piece. */
  get army(): Army | undefined { return this.formationCatalog?.armies.find((a) => a.scouts === this.armyScouts && a.cavalry === this.armyCavalry); }
  /** What one of the viewer's pieces is in the army being deployed (the server only learns the army when it is committed). */
  deploymentKind(piece: Piece): Kind { return this.army ? armyKindOf(this.army.kinds, piece.id) ?? piece.kind : piece.kind; }
  /** Whether a board may have Cavalry (13 x 13 and 15 x 15). */
  cavalryOn(size: number): boolean { return this.boot.boards.find((b) => b.size === size)?.cavalry === true; }
  chooseFormation(key: string): void {
    if (!this.canDeploy) return;
    const saved = this.formationCatalog?.saved.find((p) => `saved:${p.name}` === key);
    if (saved) { this.armyScouts = saved.scouts; this.armyCavalry = saved.cavalry; }          // a saved formation brings its army
    const preset = saved ? undefined : this.army?.predefined.find((p) => p.key === key);
    if (preset || saved) this.formationPieces = (preset?.pieces ?? saved?.pieces ?? []).map((p) => ({ ...p, to: [...p.to] }));
    this.formationPrevious = saved?.name;
    if (saved) this.formationName = saved.name;
    this.formationKey = key;
    this.selected = null;
    this.changed();
  }
  /** A different army: a predefined formation is re-applied for it (its arrangement is the same shape of play); a custom or saved arrangement of the nine pieces is kept. */
  chooseArmy(scouts: number, cavalry = 0): void {
    if (!this.canDeploy || !this.formationCatalog?.armies.some((a) => a.scouts === scouts && a.cavalry === cavalry) || (scouts === this.armyScouts && cavalry === this.armyCavalry)) return;
    this.armyScouts = scouts;
    this.armyCavalry = cavalry;
    const preset = this.army?.predefined.find((p) => p.key === this.formationKey);
    if (preset) this.formationPieces = preset.pieces.map((p) => ({ ...p, to: [...p.to] }));
    else if (this.formationKey.startsWith("saved:")) { this.formationKey = "custom"; this.formationPrevious = undefined; }
    this.selected = null;
    this.changed();
  }
  repositionFormation(piece: string, tile: number): void {
    if (!this.canDeploy || !this.formationCatalog) return;
    try { this.formationPieces = repositionDeployment(this.formationPieces, piece, tile, this.formationCatalog.zone, this.size, this.viewer!); }
    catch (error) { this.fail(error); return; }
    this.formationKey = "custom";
    this.selected = null;
    this.changed();
  }
  async saveFormation(rename = false): Promise<void> {
    if (!this.match || this.viewer === null || this.deploymentProblem) return;
    const out = await this.run(() => api.saveFormation(this.match!.id, this.viewer!, this.formationPieces, this.formationName, [this.armyScouts, this.armyCavalry], rename ? this.formationPrevious : undefined));
    if (out && this.formationCatalog) { this.formationCatalog.saved = out.saved; this.formationPrevious = this.formationName.trim(); this.formationKey = `saved:${this.formationPrevious}`; this.changed(); }
  }
  async confirmDeployment(): Promise<void> {
    if (!this.canDeploy || !this.match || this.viewer === null || this.deploymentProblem) return;
    const out = await this.run(() => api.deploy(this.match!.id, this.viewer!, this.formationPieces, [this.armyScouts, this.armyCavalry]));
    if (out) this.adopt(out.match);
  }
  private async run<T>(work: () => Promise<T>): Promise<T | null> {
    if (this.busy) return null;
    this.busy = true;
    this.changed();
    try { return await work(); }
    catch (error) { this.fail(error); return null; }
    finally { this.busy = false; this.changed(); }
  }
  fail(error: unknown): void {
    const text = error instanceof ApiError ? error.friendly : error instanceof Error ? error.message : "Something went wrong.";
    toast(text, { kind: "error" });
  }

  async newGame(game: NewGame): Promise<void> {
    const out = await this.run(() => api.newGame(game));
    if (!out) return;
    this.prefs = { ...this.prefs, mode: game.mode as Prefs["mode"], side: game.side, npc_level: game.npcLevel, size: game.size };
    void api.savePrefs({ mode: game.mode as Prefs["mode"], side: game.side, npc_level: game.npcLevel, size: game.size }).catch(() => undefined);
    this.adopt(out.match);
    void this.refreshGames();
    void this.refreshSlai();
  }

  /** The next game with the same setup as the one just finished (``swap``: the other seat, when a seat is yours or the SLAI player's). Skips the home screen. */
  async playAgain(swap = false): Promise<void> {
    if (this.match) await this.newGame(rematchOf(this.match, this.prefs, swap));
  }

  async select(id: string): Promise<void> {
    const out = await this.run(() => api.select(id));
    if (out) { this.adopt((await api.match(id)).match); }
  }

  async remove(id: string): Promise<void> {
    const out = await this.run(() => api.remove(id));
    if (!out) return;
    if (this.match?.id === id) { this.match = null; this.history = []; this.decisions = []; }
    void this.refreshGames();
    this.changed();
  }

  /** Lock in the person's plan; the computer seats then plan and the turn is played. */
  async sendPlan(): Promise<void> {
    const m = this.match;
    if (!m || this.viewer === null || !this.canPlan) return;
    const side = this.viewer;
    const out = await this.run(() => api.plan(m.id, side, this.draft.moves));
    if (out) this.absorb(out);
  }

  async sendChoice(choice: "continue" | "stop"): Promise<void> {
    const m = this.match;
    if (!m || this.viewer === null) return;
    const side = this.viewer;
    const out = await this.run(() => api.choice(m.id, side, choice));
    if (out) this.absorb(out);
  }

  async resign(): Promise<void> {
    const m = this.match;
    if (!m || this.viewer === null) return;
    const side = this.viewer;
    const out = await this.run(() => api.resign(m.id, side));
    if (!out) return;
    const known = this.history.length;
    const view = out.match;
    this.absorb({ match: view, turnsPlayed: Math.max(0, view.history.length - known) });
  }

  /** NPC v. SLAI (no person at the table): one turn, or turns until the game ends. */
  async step(): Promise<void> {
    const m = this.match;
    if (!m || this.human || this.over) return;
    const out = await this.run(() => api.step(m.id));
    if (out) this.absorb(out);
  }
  async autoRun(): Promise<void> {
    if (this.autoplay) { this.autoplay = false; this.changed(); return; }
    this.autoplay = true;
    this.changed();
    while (this.autoplay && this.match && !this.over && !this.human) {
      const m = this.match;
      const out = await this.run(() => api.step(m.id));
      if (!out) break;
      this.absorb(out);
      await this.whenIdle();
    }
    this.autoplay = false;
    this.changed();
  }

  async askAdvice(): Promise<void> {
    const m = this.match;
    if (!m || this.viewer === null || !this.canPlan) return;
    const side = this.viewer;
    const out = await this.run(() => api.advice(m.id, side));
    if (out) { this.advice = out; this.tab = "slai"; this.changed(); }
  }
  useAdvice(): void {
    if (!this.advice || !this.canPlan) return;
    if (!this.draft.load(this.advice.plan as PlanMove[])) { this.fail(new Error("The suggested plan is incompatible with this match's slot and delay rules.")); return; }
    this.selected = null;
    this.changed();
  }

  setReview(index: number | null): void {
    this.reviewing = index === null || index >= this.history.length ? null : Math.max(0, index);
    this.changed();
  }

  async savePrefs(patch: Partial<Prefs>): Promise<void> {
    this.prefs = { ...this.prefs, ...patch };
    this.changed();
    try { this.prefs = await api.savePrefs(patch); } catch (error) { this.fail(error); }
    this.changed();
    void this.refreshSlai();
  }
}
