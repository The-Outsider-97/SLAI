/** Drawing the page from the state. The markup and class names are those of the v2.2 game; only the board squares, cards and panels are rebuilt. */
import { $, $$, h, replace } from "../../../tools/web/src/dom.js";
import type { App } from "./app.js";
import {
  ACTION_HELP, ACTIONS, endgame, GLYPH, hasSpectatorControls, percent, resonatorPips, SHAPE_NAME, SIDE_CLASS, SIDE_NAME, squareLabel, squareName, targetCells,
  turnHeading, wellPips,
} from "./logic.js";
import type { HistoryEntry, MatchView, Side, SlaiStatus, Thought } from "./types.js";

const text = (id: string, value: string): void => { const el = $(`#${id}`); if (el.textContent !== value) el.textContent = value; };

export class View {
  private squares: HTMLButtonElement[] = [];
  private keys = new Map<string, string>();

  constructor(private readonly app: App) {
    const board = $("#board");
    this.squares = Array.from({ length: 25 }, (_, cell) => h("button", { class: "tile", type: "button", data: { row: String(Math.floor(cell / 5)), col: String(cell % 5) },
      attrs: { role: "gridcell" }, on: { click: () => app.press(cell) } }));
    replace(board, this.squares);
    board.addEventListener("keydown", (event) => this.arrows(event));
  }

  private arrows(event: KeyboardEvent): void {
    const at = this.squares.indexOf(document.activeElement as HTMLButtonElement);
    const step = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -5, ArrowDown: 5 }[event.key as "ArrowUp"];
    if (at < 0 || !step) return;
    event.preventDefault();
    let next = at + step;
    while (next >= 0 && next < 25 && this.squares[next]?.disabled) next += step;
    this.squares[next]?.focus();
  }

  /** Rebuild a region only when what it shows has changed, so focus and scrolling are not lost. */
  private once(region: string, key: unknown, build: () => void): void {
    const next = JSON.stringify(key);
    if (this.keys.get(region) === next) return;
    this.keys.set(region, next);
    build();
  }

  render(): void {
    const app = this.app;
    const match = app.match;
    this.tabs();
    this.log();
    if (!match) return;
    this.header(match);
    this.players(match);
    this.board(match);
    this.cards(match);
    this.controls(match);
    this.score(match);
    if (app.tab === "slai") this.slai(match);
    this.overlay(match);
  }

  private header(match: MatchView): void {
    const heading = turnHeading(match);
    const label = $("#turn-label");
    text("turn-label", heading.text);
    label.className = heading.className;
    text("actions-label", match.over ? match.resultText.toUpperCase() : `ACTIONS: ${match.actionsLeft} · TURN ${match.turn} / ${match.maxTurns}`);
    const select = $<HTMLSelectElement>("#mode-select");
    if (document.activeElement !== select) select.value = match.mode;
    for (const option of Array.from(select.options)) option.disabled = !this.app.slaiAvailable && option.value !== "player-npc";
  }

  private players(match: MatchView): void {
    for (const side of [1, 2] as const) {
      text(`p${side}-resonators`, resonatorPips(match.resonators[side - 1] ?? 0));
      text(`p${side}-wells`, wellPips(match.wells[side - 1] ?? 0));
      const seat = match.seats.find((s) => s.side === side);
      text(`p${side}-seat`, seat ? seat.label : "");
      $(`#player-${side}`).classList.toggle("active", !match.over && match.active === side);
    }
  }

  private board(match: MatchView): void {
    const app = this.app;
    const targets = app.canAct && app.prefs.show_targets ? targetCells(match, app.selected) : new Set<number>();
    const advised = new Set<number>();
    const first = app.advice?.actions[0];
    if (first && app.canAct) {
      if (first.kind !== "SHIFT") advised.add(first.arg);
      else for (const t of match.targets?.SHIFT ?? []) if (t.options.some((o) => o.arg === first.arg)) advised.add(t.cell);
    }
    this.squares.forEach((button, cell) => {
      const tile = match.board[cell] ?? null;
      const well = match.wellSquares.includes(cell);
      const classes = ["tile"];
      if (well) classes.push("well");
      if (tile) classes.push(`tile-${tile.color}`);
      if (tile?.lock) classes.push("locked");
      if (targets.has(cell)) classes.push("target");
      if (advised.has(cell)) classes.push("advised");
      if (app.lastSquares.includes(cell)) classes.push("last-move");
      if (match.winPath.includes(cell)) classes.push("win-path", `win-${SIDE_CLASS[(match.winner ?? 1) as Side] ?? "red"}`);
      button.className = classes.join(" ");
      button.disabled = !app.canAct;
      const label = squareLabel(match, cell) + (targets.has(cell) ? `, can ${app.selected?.toLowerCase()}` : "");
      button.setAttribute("aria-label", label);
      button.title = label;
      this.once(`cell-${cell}`, [tile, well, match.positions], () => {
        const parts: HTMLElement[] = [h("span", { class: "coord", text: squareName(cell), attrs: { "aria-hidden": "true" } })];
        if (tile) {
          parts.push(h("span", { class: "path-glyph", text: GLYPH[tile.type], css: { transform: `rotate(${tile.rotation}deg)` } }));
          if (tile.lock) parts.push(h("span", { class: `resonator r-${tile.lock}`, text: "⬢" }));
        }
        if (well) parts.push(h("span", { class: `well-icon${tile?.lock ? ` owner-${tile.lock}` : ""}`, text: "⚡" }));
        const here = ([1, 2] as const).filter((side) => match.positions[side - 1] === cell);
        if (here.length) parts.push(h("span", { class: "tokens" }, here.map((side) => h("span", { class: `token token-${side}`, text: "◉" }))));
        replace(button, parts);
      });
    });
    let hint = "";
    if (!match.over) {
      if (app.busy === "advice") hint = "SLAI is looking at your position ...";
      else if (app.canAct) hint = app.selected ? ACTION_HELP[app.selected] : "Choose an action card.";
      else if (match.toMove === "slai") hint = app.paused ? "Paused." : app.busy === "think" ? "SLAI is thinking ..." : "SLAI's turn.";
      else if (match.toMove === "npc") hint = app.paused ? "Paused." : "The NPC is moving.";
    }
    text("hint", hint);
  }

  private cards(match: MatchView): void {
    const app = this.app;
    const next = match.upcoming.map((type) => `${GLYPH[type]} ${SHAPE_NAME[type]}`);
    this.once("cards", [app.selected, app.canAct, match.targets, next, match.tilesLeft], () => {
      const focused = (document.activeElement as HTMLElement | null)?.dataset["action"];
      replace($("#action-cards"), ACTIONS.map((action, index) => h("button", {
        class: `card${app.selected === action && app.canAct ? " selected" : ""}`, type: "button", data: { action },
        disabled: !app.canAct || !targetCells(match, action).size,
        attrs: { "aria-pressed": String(app.selected === action), title: `${ACTION_HELP[action]} (key ${index + 1})` },
        on: { click: () => app.select(action) },
      }, h("span", { text: action }),
      action === "PLACE" ? h("span", { class: "next", text: next.length ? `next: ${next.join(", then ")}` : "no tiles left" }) : null)));
      if (focused) $$<HTMLButtonElement>("#action-cards button").find((b) => b.dataset["action"] === focused)?.focus();
    });
  }

  private controls(match: MatchView): void {
    const app = this.app;
    this.once("controls", [match.id, match.over, match.toMove, app.busy, app.paused, app.slaiAvailable, this.app.overlayHidden], () => {
      const button = (label: string, run: () => void, disabled = false): HTMLButtonElement => h("button", { class: "deck-btn", type: "button", text: label, disabled, on: { click: run } });
      const items: HTMLElement[] = [];
      if (match.over) {
        items.push(button("NEW MATCH", () => void app.restart()), button("EXPORT MATCH", () => void app.exportMatch()));
      } else if (hasSpectatorControls(match)) {
        const running = !app.paused;
        items.push(
          button(running ? "PAUSE" : "RUN", () => (running ? app.pause() : app.resume())),
          button("STEP", () => { app.pause(); void app.step(); }, running || app.busy !== ""),
          button("PLAY TO END", () => void app.playOut(), app.busy === "playout"),
        );
        if (app.busy === "playout") items.push(h("span", { class: "deck-note", text: "Playing out ..." }));
      } else {
        if (app.paused && match.toMove !== "player") items.push(button("RESUME", () => app.resume()));
        items.push(button("ASK SLAI", () => void app.advise(), !app.canAct || !app.slaiAvailable), button("RESIGN", () => void app.resign(), app.busy === "new"));
      }
      replace($("#deck-controls"), items);
    });
  }

  private log(): void {
    this.once("log", this.app.lines, () => {
      replace($("#log-box"), this.app.lines.map((line) => h("p", { class: line.kind === "game" ? "" : `log-${line.kind}`, text: line.text })));
    });
  }

  private tabs(): void {
    const app = this.app;
    for (const tab of $$<HTMLButtonElement>(".tab")) {
      const on = tab.dataset["tab"] === app.tab;
      tab.classList.toggle("active", on);
      tab.setAttribute("aria-selected", String(on));
    }
    $("#comms-panel").classList.toggle("hidden", app.tab !== "comms");
    $("#score-panel").classList.toggle("hidden", app.tab !== "score");
    $("#slai-panel").classList.toggle("hidden", app.tab !== "slai");
  }

  private score(match: MatchView): void {
    const record = match.record;
    text("score-mode", `Mode: ${match.modeLabel}`);
    text("score-turn", `Turn: ${record.turns}`);
    text("score-wells", `Wells — Red: ${record.wells.red} / Blue: ${record.wells.blue}`);
    text("score-winner", `Winner: ${record.winner}`);
    text("score-score", `Score: ${record.score}`);
    text("score-points", `Points: ${record.points}`);
    const board = this.app.scoreboard;
    this.once("tally", board.tally, () => {
      replace($("#score-tally"), board.tally.length
        ? board.tally.map((t) => h("p", { text: `${t.a} ${t.winsA} : ${t.winsB} ${t.b}${t.draws ? ` (${t.draws} drawn)` : ""}` }))
        : h("p", { class: "empty-history", text: "No completed matches yet." }));
    });
    this.once("history", board.history, () => {
      replace($("#score-history"), board.history.length ? board.history.map(historyCard) : h("p", { class: "empty-history", text: "No completed matches yet." }));
    });
  }

  private slai(match: MatchView): void {
    const app = this.app;
    const status = app.slai;
    const thought = app.advice?.explanation ?? match.thought;
    this.once("slai", [status, thought, match.learning, app.prefs.learning, app.slaiAvailable], () => {
      if (!app.slaiAvailable) { replace($("#slai-box"), card("SLAI", h("p", { text: "SLAI is not available in this installation." }))); return; }
      replace($("#slai-box"), decisionCard(thought, !!app.advice), learningCard(app, status, match), opponentCard(app, status), agentsCard(status));
    });
  }

  private overlay(match: MatchView): void {
    const overlay = $("#endgame-overlay");
    const show = match.over && !this.app.overlayHidden;
    const wasHidden = overlay.classList.contains("hidden");
    overlay.classList.toggle("hidden", !show);
    if (!show) return;
    const end = endgame(match);
    text("endgame-headline", end.headline);
    $("#endgame-headline").className = end.className;
    text("endgame-subtitle", end.subtitle);
    text("endgame-winner", end.winner);
    text("endgame-learned", learnedNote(match));
    if (wasHidden) $<HTMLButtonElement>("#restart-btn").focus();
  }
}

function learnedNote(match: MatchView): string {
  const entry = Object.values(match.learning ?? {})[0];
  if (!entry) return "";
  if (entry.learner.status !== "finished") return "SLAI did not learn from this match (learning is off or evaluating).";
  const updated = entry.learner.head?.updated ? " and updated its policy" : "";
  return `SLAI recorded ${entry.learner.decisions ?? 0} decisions from this match${updated}.`;
}

function historyCard(entry: HistoryEntry): HTMLElement {
  const line = (value: string, className = ""): HTMLElement => h("p", { class: className, text: value });
  return h("article", { class: "history-card" },
    line(`Match ${entry.number} · ${new Date(entry.at * 1000).toLocaleString()}`, "history-top"),
    line(`Mode: ${entry.mode}`),
    line(`Winner: ${entry.winner}${entry.winner === "Draw" ? "" : ` (${entry.winner.startsWith("Red") ? entry.red : entry.blue})`}`),
    line(`Turns/Rounds: ${entry.turns} / ${entry.rounds}`),
    line(`Wells — Red: ${entry.wells.red} / Blue: ${entry.wells.blue}`),
    line(`Score: ${entry.score}`),
    line(`Points: ${entry.points}`),
    line(`AI actions logged: ${entry.aiActions}`));
}

function card(title: string, ...children: Array<Node | null>): HTMLElement {
  return h("section", { class: "slai-card" }, h("h6", { text: title }), children);
}

function pairs(rows: Array<[string, string]>): HTMLElement {
  return h("dl", {}, rows.map(([term, value]) => [h("dt", { text: term }), h("dd", { text: value })]));
}

function decisionCard(thought: Thought | null, advice: boolean): HTMLElement {
  if (!thought) return card("Last decision", h("p", { text: "Nothing decided yet. SLAI explains each of its turns here." }));
  const learner = thought.learner.used
    ? `${thought.learner.mode}: chose with probability ${percent(thought.learner.probability)}${thought.learner.overridden ? ", overruled" : ""}`
    : thought.learner.mode === "off" ? "off" : "not consulted";
  const rows: Array<[string, string]> = [
    ["Side", `${SIDE_NAME[thought.side]}, turn ${thought.turn}`],
    ["Learner", learner],
    ["Searched", `${thought.search.turns} turns, ${thought.search.answered} answered`],
    ["Time", `${Math.round(thought.ms)} ms`],
  ];
  if (thought.turnPlayed.playout) rows.push(["Playouts", `value ${thought.turnPlayed.playout["value"]?.toFixed(2) ?? "-"}, lost ${percent(thought.turnPlayed.playout["lossShare"])}`]);
  if (thought.turnPlayed.expectedReplyText.length) rows.push(["Expects", thought.turnPlayed.expectedReplyText.join(", then ")]);
  if (thought.search.overridden) rows.push(["Guardrail", "replaced the chosen style with a sounder turn"]);
  if (thought.search.vetoed) rows.push(["Risk", "vetoed; a safer turn was played"]);
  return card(advice ? "Advice for you" : "Last decision",
    h("p", { class: "strong", text: thought.styleLabel }),
    h("p", { text: thought.styleNote }),
    thought.conclusions.length ? h("ul", {}, thought.conclusions.map((c) => h("li", { text: `• ${c}` }))) : null,
    thought.tactics.length ? h("ul", {}, thought.tactics.slice(0, 3).map((t) => h("li", { text: `◦ ${t.note}` }))) : null,
    pairs(rows),
    h("details", {}, h("summary", { text: "What each stage did" }), pairs(Object.entries(thought.stages))));
}

function learningCard(app: App, status: SlaiStatus | null, match: MatchView): HTMLElement {
  const learning = status?.learning;
  const select = h("select", { attrs: { "aria-label": "Learning mode" }, on: { change: () => void app.savePrefs({ learning: select.value as "off" | "evaluate" | "train" }) } },
    [["off", "Off"], ["evaluate", "Evaluate (no changes)"], ["train", "Train"]].map(([value, label]) => h("option", { value: value ?? "", text: label ?? "" })));
  select.value = app.prefs.learning;
  const p = learning?.pipeline;
  return card("Learning",
    select,
    learning && !learning.available && learning.mode !== "off" ? h("p", { text: `Not available: ${learning.error ?? "unknown reason"}` }) : null,
    p ? pairs([
      ["Decisions", String(p.decisionsRecorded)], ["Rewards", String(p.rewardEventsRecorded)], ["Matches", String(p.episodesFinished)],
      ["Updates", String(p.optimizerSteps)], ["Changed", p.parametersChanged ? "yes, this run" : "not this run"], ["Saved", `${p.checkpointsSaved} checkpoint(s)`],
    ]) : null,
    status?.weights ? h("p", { text: `Evaluation weights: ${status.weights}.` }) : null,
    match.learning ? h("p", { text: learnedNote(match) }) : null,
    h("div", { class: "row" },
      h("button", { class: "btn small", type: "button", text: "Save now", disabled: app.prefs.learning !== "train", on: { click: () => void app.flushLearning() } }),
      h("button", { class: "btn small", type: "button", text: "Verify record", on: { click: () => void app.verifyAudit() } })));
}

function opponentCard(app: App, status: SlaiStatus | null): HTMLElement {
  const models = Object.values(status?.models ?? {}).filter((m) => (m.turnsSeen ?? 0) > 0 || (m.games ?? 0) > 0);
  return card("Opponents",
    models.length ? h("div", {}, models.map((m) => h("p", {
      text: `${m.key === "player" ? "You" : m.key}: ${m.games ?? 0} match(es), leans ${m.likelyStyle ?? "-"} (confidence ${percent(m.confidence)}), foreseen ${m.forecastHits ?? 0} of ${m.forecastTotal ?? 0}.`,
    }))) : h("p", { text: "Nothing learned about an opponent yet in this run." }),
    h("div", { class: "row" }, h("button", { class: "btn small", type: "button", text: "Forget", on: { click: () => void app.forgetOpponents() } })));
}

function agentsCard(status: SlaiStatus | null): HTMLElement {
  const agents = status?.agents;
  if (!agents) return card("SLAI agents", h("p", { text: "Reading ..." }));
  return card("SLAI agents",
    h("p", { text: `${agents.ready} of ${agents.total} ready.` }),
    pairs(Object.values(agents.agents).map((a) => [a.label, a.state === "ready" ? a.purpose : `${a.state}${a.error ? `: ${a.error}` : ""}`])));
}
