/** The page's state and what can be done to it. The view reads it; nothing else talks to the server. The server is the authority on the game: this keeps what
 *  it last sent, asks the computer seats for one action at a time (so a person can follow them) and keeps the system log. */
import { confirmDialog, saveBlob, toast } from "../../../tools/web/src/ui.js";
import { api, ApiError, type NewMatch } from "./api.js";
import { keepSelection, modeNeedsSlai, newestFirst, shiftOptions, targetCells, thoughtLine } from "./logic.js";
import type { ActionKind, Advice, Bootstrap, MatchView, Prefs, Scoreboard, ShiftOption, Side, SlaiStatus } from "./types.js";

export type Tab = "comms" | "score" | "slai";
export interface LogLine { text: string; kind: "game" | "slai" | "error" }

export class App {
  boot!: Bootstrap;
  prefs!: Prefs;
  match: MatchView | null = null;
  scoreboard: Scoreboard = { history: [], tally: [] };
  slai: SlaiStatus | null = null;
  advice: Advice | null = null;
  selected: ActionKind | null = null;
  lines: LogLine[] = [{ text: "System ready.", kind: "game" }];
  lastSquares: number[] = [];
  tab: Tab = "comms";
  busy: "" | "move" | "think" | "playout" | "advice" | "new" = "";
  paused = false;
  overlayHidden = false;
  private seen = 0;
  private generation = 0;                    // a new match (or a pause) makes every scheduled computer action stale
  private timer: number | undefined;
  private listeners = new Set<() => void>();
  onChooseShift: (cell: number, options: ShiftOption[]) => void = () => undefined;

  subscribe(fn: () => void): () => void { this.listeners.add(fn); return () => { this.listeners.delete(fn); }; }
  changed(): void { for (const fn of [...this.listeners]) fn(); }

  // ------------------------------------------------------------------------------------------------------------------------------- derived
  get canAct(): boolean { return !!this.match && !this.match.over && this.match.toMove === "player" && this.busy === ""; }
  get computerToMove(): boolean { return !!this.match && !this.match.over && (this.match.toMove === "npc" || this.match.toMove === "slai"); }
  get slaiAvailable(): boolean { return this.boot.slai.available; }

  // ------------------------------------------------------------------------------------------------------------------------------- the log
  note(text: string, kind: LogLine["kind"] = "game"): void {
    this.lines = newestFirst(this.lines, [{ text, kind }]);
  }

  fail(error: unknown): void {
    const message = error instanceof ApiError ? error.friendly : error instanceof Error ? error.message : String(error);
    this.note(message, "error");
    toast(message, { kind: "error" });
  }

  // ------------------------------------------------------------------------------------------------------------------------------- matches
  async load(boot: Bootstrap): Promise<void> {
    this.boot = boot;
    this.prefs = boot.prefs;
    this.scoreboard = boot.scoreboard;
    if (boot.recovered) this.note(boot.recovered, "error");
    if (!boot.slai.available) this.note("SLAI is not available here: only Player v. NPC can be played.", "error");
    else if (Object.keys(boot.slai.unavailable ?? {}).length) this.note(`SLAI agents not loaded: ${Object.keys(boot.slai.unavailable ?? {}).join(", ")}. Their stages use a fallback.`, "error");
    if (boot.current) {
      this.adopt(boot.current);
      if (boot.restored) this.note(boot.restored);
    } else {
      await this.newMatch();
    }
    void this.refreshSlai();
  }

  /** Show a match from the beginning of what is known about it. */
  adopt(match: MatchView): void {
    this.stop();
    this.match = match;
    this.seen = 0;
    this.advice = null;
    this.paused = false;
    this.overlayHidden = false;
    this.lastSquares = [];
    this.lines = [];
    this.note(`${match.modeLabel}. ${match.seats.map((s) => `${s.side === 1 ? "Red" : "Blue"}: ${s.label}`).join(", ")}.`);
    this.absorb(match);
  }

  /** Take in what the server sent back: new log lines, the position, the next thing to do. */
  absorb(match: MatchView): void {
    const wasOver = this.match?.id === match.id && this.match.over;
    for (const entry of match.log) {
      if (entry.n <= this.seen) continue;
      this.note(entry.text);
      this.seen = entry.n;
    }
    const last = [...match.log].reverse().find((e) => e.arg !== null && e.kind !== "SHIFT");
    if (match.log.length) this.lastSquares = last && last.arg !== null ? [last.arg] : [];
    this.match = match;
    this.selected = keepSelection(match, this.selected);
    if (match.over && !wasOver) {
      void this.refreshScoreboard();
      void this.refreshSlai();
    }
    this.changed();
    this.schedule();
  }

  async newMatch(options: Partial<NewMatch> = {}): Promise<void> {
    const p = this.prefs;
    const request: NewMatch = { mode: options.mode ?? p.mode, side: options.side ?? p.side, first: options.first ?? p.first, npcLevel: options.npcLevel ?? p.npc_level };
    if (!this.slaiAvailable && modeNeedsSlai(request.mode)) request.mode = "player-npc";
    this.stop();
    this.busy = "new";
    this.changed();
    try {
      const { match } = await api.newMatch(request);
      this.prefs = { ...p, mode: request.mode, side: request.side, first: request.first, npc_level: request.npcLevel };
      this.busy = "";
      this.adopt(match);
    } catch (error) {
      this.busy = "";
      this.fail(error);
      this.changed();
      this.schedule();
    }
  }

  /** Starting over throws an unfinished match away from the screen, so a match with moves in it is confirmed first. */
  async restart(options: Partial<NewMatch> = {}): Promise<boolean> {
    if (this.match && !this.match.over && this.match.count > 0) {
      const wasPaused = this.paused;
      this.pause();
      const yes = await confirmDialog({ title: "Start a new match?", message: "The current match is left unfinished. It does not count for the scoreboard or for learning.", confirmLabel: "New match" });
      if (!yes) { if (!wasPaused) this.resume(); this.changed(); return false; }
    }
    await this.newMatch(options);
    return true;
  }

  // ------------------------------------------------------------------------------------------------------------------------------- a person's turn
  select(action: ActionKind): void {
    if (!this.match || !this.canAct || !targetCells(this.match, action).size) return;
    this.selected = action;
    this.changed();
  }

  press(cell: number): void {
    const match = this.match;
    if (!match || !this.canAct || !this.selected || !targetCells(match, this.selected).has(cell)) return;
    if (this.selected !== "SHIFT") { void this.act(this.selected, cell); return; }
    const options = shiftOptions(match, cell);
    const only = options.length === 1 ? options[0] : undefined;
    if (only) void this.act("SHIFT", only.arg);
    else if (options.length) this.onChooseShift(cell, options);
  }

  async act(kind: ActionKind, arg: number): Promise<void> {
    const match = this.match;
    if (!match || !this.canAct) return;
    const generation = this.generation;
    this.busy = "move";
    this.changed();
    try {
      const answer = await api.action(match.id, kind, arg, this.seen);
      if (generation !== this.generation) return;
      this.busy = "";
      this.advice = null;
      this.absorb(answer.match);
    } catch (error) {
      if (generation !== this.generation) return;
      this.busy = "";
      this.fail(error);
      this.changed();
    }
  }

  async advise(): Promise<void> {
    const match = this.match;
    if (!match || !this.canAct) return;
    const generation = this.generation;
    this.busy = "advice";
    this.changed();
    try {
      const advice = await api.advice(match.id);
      if (generation !== this.generation) return;
      this.advice = advice;
      this.note(`SLAI advises: ${advice.text.join(" then ")} (${advice.explanation.styleLabel})`, "slai");
      const first = advice.actions[0];
      if (first) this.selected = first.kind;
    } catch (error) {
      this.fail(error);
    }
    this.busy = "";
    this.changed();
  }

  async resign(): Promise<void> {
    const match = this.match;
    if (!match || match.over || !match.hasPerson) return;
    const side: Side = match.viewer;
    if (!(await confirmDialog({ title: "Resign this match?", message: "The opponent wins the match.", confirmLabel: "Resign", danger: true }))) return;
    this.stop();
    try {
      this.absorb((await api.resign(match.id, side, this.seen)).match);
    } catch (error) {
      this.fail(error);
      this.changed();
    }
  }

  // ------------------------------------------------------------------------------------------------------------------------------- the computer seats
  /** Cancel whatever is scheduled; answers already on their way are ignored. */
  stop(): void {
    this.generation += 1;
    if (this.timer !== undefined) window.clearTimeout(this.timer);
    this.timer = undefined;
    this.busy = "";
  }

  pause(): void {
    this.paused = true;
    if (this.timer !== undefined) window.clearTimeout(this.timer);
    this.timer = undefined;
    this.changed();
  }

  resume(): void {
    this.paused = false;
    this.changed();
    this.schedule();
  }

  private schedule(): void {
    if (this.timer !== undefined || this.paused || this.busy !== "" || !this.computerToMove) return;
    const generation = this.generation;
    this.timer = window.setTimeout(() => {
      this.timer = undefined;
      if (generation === this.generation && !this.paused) void this.step();
    }, this.prefs.step_ms);
  }

  async step(): Promise<void> {
    const match = this.match;
    if (!match || !this.computerToMove || this.busy !== "") return;
    const generation = this.generation;
    this.busy = "think";
    this.changed();
    try {
      const answer = await api.step(match.id, this.seen);
      if (generation !== this.generation) return;
      this.busy = "";
      const thought = answer.match.thought;
      if (answer.played.decided && thought && thought.side === answer.played.side && this.prefs.show_reasoning) this.note(thoughtLine(thought), "slai");
      this.absorb(answer.match);
      if (thought && this.tab === "slai") void this.refreshSlai();
    } catch (error) {
      if (generation !== this.generation) return;
      this.busy = "";
      this.paused = true;                    // never retry on its own: the person decides
      this.fail(error);
      this.changed();
    }
  }

  /** NPC v. SLAI without watching: ask the server for a few turns at a time until the match ends or Pause is pressed. */
  async playOut(): Promise<void> {
    const match = this.match;
    if (!match || match.over || match.hasPerson) return;
    this.stop();
    this.paused = false;
    const generation = this.generation;
    this.busy = "playout";
    this.changed();
    try {
      let current = match;
      while (!current.over && !this.paused && generation === this.generation) {
        const answer = await api.auto(current.id, 4, this.seen);
        if (generation !== this.generation) return;
        current = answer.match;
        this.absorb(current);
      }
    } catch (error) {
      if (generation !== this.generation) return;
      this.fail(error);
      this.paused = true;
    }
    if (generation !== this.generation) return;
    this.busy = "";
    this.changed();
    this.schedule();
  }

  async exportMatch(): Promise<void> {
    if (!this.match) return;
    try {
      const file = await api.exportMatch(this.match.id);
      saveBlob(file.blob, file.filename);
    } catch (error) { this.fail(error); this.changed(); }
  }

  // ------------------------------------------------------------------------------------------------------------------------------- panels and settings
  showTab(tab: Tab): void {
    this.tab = tab;
    this.changed();
    if (tab === "slai") void this.refreshSlai();
    if (tab === "score") void this.refreshScoreboard();
  }

  async refreshScoreboard(): Promise<void> {
    try { this.scoreboard = await api.scoreboard(); this.changed(); } catch { /* listed again on the next change */ }
  }
  async refreshSlai(): Promise<void> {
    try { this.slai = await api.slai(); this.changed(); } catch { /* the panel says it is not there */ }
  }

  async savePrefs(patch: Partial<Prefs>): Promise<void> {
    try {
      this.prefs = await api.savePrefs(patch);
      this.changed();
      if ("learning" in patch) void this.refreshSlai();
    } catch (error) { this.fail(error); this.changed(); }
  }

  async flushLearning(): Promise<void> {
    try {
      await api.flushLearning();
      toast("Learning saved.", { kind: "ok" });
      await this.refreshSlai();
    } catch (error) { this.fail(error); this.changed(); }
  }

  async verifyAudit(): Promise<void> {
    try {
      const r = await api.audit();
      if (!r.present) toast("Nothing has been recorded yet: a record is written when the SLAI player learns from a finished match.");
      else if (r.ok) toast(`The learning record is intact: ${r.records} entries (${r.authenticity}).`, { kind: "ok" });
      else toast("The learning record does not verify. See learning/audit.jsonl in the data folder.", { kind: "error" });
    } catch (error) { this.fail(error); this.changed(); }
  }

  async forgetOpponents(): Promise<void> {
    if (!(await confirmDialog({ title: "Forget what SLAI knows about opponents?", message: "The style models of you and of each NPC level are deleted. The learned policy is not changed.", confirmLabel: "Forget", danger: true }))) return;
    try { await api.forgetOpponents(); await this.refreshSlai(); } catch (error) { this.fail(error); this.changed(); }
  }
}
