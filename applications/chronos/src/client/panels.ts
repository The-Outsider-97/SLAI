/** The page furniture around the board: header (scores, phase), the left column (rules, controls, log) and the right column (SLAI, scoreboard, games, settings). */
import { appearanceControls, type Appearance } from "../../../tools/web/src/theme.js";
import { h, labelled } from "../../../tools/web/src/dom.js";
import { glyph } from "../../../tools/web/src/icons.js";
import { openDialog, saveBlob, toast } from "../../../tools/web/src/ui.js";
import { api } from "./api.js";
import type { App, Tab } from "./app.js";
import { newGameDialog } from "./dialogs.js";
import { planRows, searchRows } from "./search-view.js";
import { KIND_LABEL, KIND_REACH, KIND_VALUE, SIDE_NAME, describeMove, planProblem, reasonText, scoreText, tileName } from "./logic.js";
import { BOARD_STYLES } from "./model3d.js";
import type { AgentStatus, BridgeStatus, Explanation, IndependentCheck, Learning, Side, SlaiStatus } from "./types.js";

const pct = (v: number | undefined, digits = 0): string => (v === undefined || !Number.isFinite(v) ? "–" : `${(v * 100).toFixed(digits)}%`);
const num = (v: number | undefined | null, digits = 2): string => (v === undefined || v === null || !Number.isFinite(v) ? "–" : v.toFixed(digits));
const seatText = (kind: string, level?: string): string => (kind === "player" ? "Person" : kind === "slai" ? "SLAI" : `NPC ${level ?? ""}`.trim());

// ---------------------------------------------------------------------------------------------------------------------------------------- header
export function renderHeader(app: App, root: HTMLElement): void {
  const m = app.match;
  const p = m ? (app.playback ? app.playback.record.slots[Math.max(0, app.playback.frame - 1)]?.points ?? m.board.points : m.board.points) : [0, 0];
  const win = m?.rules.winPoints ?? app.boot.rules.winPoints;
  let phase = "NO GAME";
  let turn = "Start a new game";
  let tone = "";
  if (m) {
    if (m.phase === "over") { phase = "GAME OVER"; turn = m.outcome?.kind === "draw" ? "DRAW" : `${SIDE_NAME[(m.outcome?.winner ?? 0) as Side].toUpperCase()} WINS`; tone = m.outcome?.winner === 1 ? "p1" : "p0"; }
    else if (app.playback) { phase = "RESOLVING"; turn = `SLOT ${Math.max(1, app.playback.frame)} / ${app.playback.record.slots.length}`; }
    else if (m.phase === "choice") { phase = "SECRET CHOICE"; turn = app.viewer !== null && m.needsChoice[app.viewer] ? "YOUR DECISION" : "WAITING FOR THE OTHER SIDE"; }
    else if (m.phase === "deployment") { phase = "SECRET DEPLOYMENT"; turn = "CHOOSE AND CONFIRM YOUR FORMATION"; }
    else if (!app.human) { phase = "WATCHING"; turn = `TURN ${m.board.turn}${m.board.suddenDeath ? " · SUDDEN DEATH" : ""}`; }
    else { phase = m.board.suddenDeath ? "SUDDEN DEATH" : "PLANNING"; turn = app.myPlanSent ? "WAITING" : `YOUR PLAN · TURN ${m.board.turn}`; tone = `p${app.viewer ?? 0}`; }
  }
  root.replaceChildren(
    h("div", { class: "brand" }, h("img", { attrs: { src: "/assets/logo.svg", alt: "", width: 32, height: 32 } }), h("h1", { class: "neon", text: "CHRONOS" }), h("span", { class: "tag", text: "Clash of Wills" })),
    h("div", { class: "scoredisplay", attrs: { "aria-live": "polite" } },
      h("span", { class: "cap", text: "CORE POINTS" }),
      h("div", { class: "pts" }, h("b", { class: "p0", text: `P1: ${p[0]}` }), h("span", { class: "sep", text: "/" }), h("b", { class: "p1", text: `P2: ${p[1]}` })),
      h("span", { class: "target", text: `TARGET ${win}+ · ROUNDS ${app.history.length}` })),
    h("div", { class: "phase" },
      h("div", { class: "cap", text: phase }), h("div", { class: `turn ${tone}`, text: turn }),
      h("div", { class: "head-actions" },
        h("button", { class: "btn small primary", type: "button", text: "New game", on: { click: () => newGameDialog(app) } }),
        h("button", { class: "btn small", type: "button", attrs: { "aria-pressed": String(!app.sidebarHidden) }, text: app.sidebarHidden ? "Show panel" : "Hide panel", on: { click: () => { app.sidebarHidden = !app.sidebarHidden; app.changed(); } } }))));
}

// ---------------------------------------------------------------------------------------------------------------------------------------- left column
export function logLines(app: App): string[] {
  const out: string[] = [];
  for (const rec of app.history) {
    const size = app.size;
    out.push(`Turn ${rec.turn}${rec.suddenDeath ? " · Sudden Death" : ""}`);
    for (const slot of rec.slots) {
      for (const mv of slot.moves) out.push(`  ${slot.slot + 1}. ${describeMove(size, mv)}`);
      if (slot.eliminated.length) out.push(`     ✕ ${slot.eliminated.join(", ")}`);
    }
    if (rec.choices) out.push(`  Secret choices: P1 ${rec.choices[0]}, P2 ${rec.choices[1]}`);
    if (rec.note) out.push(`  ${rec.note}`);
    if (rec.points) out.push(`  Core points ${rec.points[0]}–${rec.points[1]}`);
    if (rec.outcome && rec.outcome.kind !== "mutual") out.push(`  → ${rec.outcome.kind === "draw" ? "Draw" : `${SIDE_NAME[(rec.outcome.winner ?? 0) as Side]} wins`}: ${reasonText(rec.outcome.reason, app.match?.rules.winPoints)}`);
  }
  return out;
}

export function renderControls(app: App, root: HTMLElement): void {
  const m = app.match;
  const blocks: HTMLElement[] = [];
  const endgame = app.playback ? (app.playback.frame === 0
    ? { alternativeVictory: app.playback.record.alternativeVictoryBefore, scoringPotential: app.playback.record.scoringPotentialBefore }
    : app.playback.record.slots[app.playback.frame - 1]) : (app.reviewing !== null ? app.history[app.reviewing] : m?.board);
  if (endgame?.alternativeVictory) {
    const potential = endgame.scoringPotential;
    blocks.push(h("section", { class: "card flat", attrs: { role: "status" } },
      h("h3", { text: "First core-point lead wins" }), h("p", { class: "small", text:
        `At least one side cannot reach ${m?.rules.winPoints ?? app.boot.rules.winPoints} points with its remaining material.` +
        (potential ? ` Maximum scoring potential: P1 ${potential[0]}, P2 ${potential[1]}.` : "") +
        " Equal core points keep the game going. Strategos elimination still takes precedence." })));
  }
  const seats = m ? h("div", { class: "seats" },
    h("span", { class: "p0", text: `P1 · ${seatText(m.seats[0].kind, m.seats[0].level)}` }), h("span", { class: "p1", text: `P2 · ${seatText(m.seats[1].kind, m.seats[1].level)}` })) : null;
  blocks.push(h("section", { class: "card flat" },
    h("h3", { class: "cap-title", text: "Commander status" }),
    h("p", { class: "small", text: `Eliminate the enemy Strategos, or hold ${m?.rules.winPoints ?? app.boot.rules.winPoints} core points. If both Strategoi fall in one slot, each side secretly chooses to continue or stop.` }),
    m ? h("p", { class: "small muted", text: `${m.modeLabel} · ${m.rules.size} × ${m.rules.size} board · turn limit ${m.rules.maxTurns}` }) : null, seats));

  // the selected piece
  const sel = app.selected ? m?.board.pieces.find((q) => q.id === app.selected) : undefined;
  if (sel) blocks.push(h("section", { class: "card flat" }, h("h3", { class: "cap-title", text: `${KIND_LABEL[sel.kind]} ${sel.id}` }),
    h("p", { class: "small", text: `${KIND_REACH[sel.kind]} ${scoreText(sel.kind)}` }),
    sel.kind === "cavalry" ? h("p", { class: "small", text: `Material value ${KIND_VALUE[sel.kind]}. A Cavalry on the centre means no side holds it for the tiebreak, and Cavalry do not count towards the fewest-pieces tiebreak.` }) : null,
    h("p", { class: "small muted", text: "Click a highlighted tile, or drag the piece there. Dashed tiles are further than one step away: an enemy on any tile on the way blocks the move." })));

  const actions = h("div", { class: "actions" });
  const add = (...items: Array<HTMLElement | null>): void => { for (const item of items) if (item) actions.append(item); };
  if (m?.phase === "deployment" && app.human) {
    const catalog = app.formationCatalog;
    const select = h("select", { class: "input", attrs: { "aria-label": "Opening formation" } },
      (app.army?.predefined ?? []).map((p) => h("option", { value: p.key, text: p.label, selected: p.key === app.formationKey })),
      h("option", { value: "custom", text: "Custom", selected: app.formationKey === "custom" }),
      (catalog?.saved ?? []).map((p) => h("option", { value: `saved:${p.name}`, text: `Saved: ${p.name} (${p.scouts} Scouts${p.cavalry ? `, ${p.cavalry} Cavalry` : ""})`, selected: `saved:${p.name}` === app.formationKey })));
    select.addEventListener("change", () => app.chooseFormation(select.value));
    const classic = app.boot.rules.classicArmy ?? [app.boot.rules.classicScouts ?? 6, 0];
    const armySelect = h("select", { class: "input", attrs: { "aria-label": "Starting army" } },
      (catalog?.armies ?? []).map((a) => h("option", { value: `${a.scouts}/${a.cavalry}`, text: `${a.label}${a.scouts === classic[0] && a.cavalry === classic[1] ? " (Classic)" : ""}`, selected: a.scouts === app.armyScouts && a.cavalry === app.armyCavalry })));
    armySelect.addEventListener("change", () => { const [s, c] = armySelect.value.split("/").map(Number); app.chooseArmy(s ?? 6, c ?? 0); });
    const cap = catalog?.capacity ?? 9;
    const name = h("input", { class: "input", value: app.formationName, attrs: { "aria-label": "Custom formation name", maxlength: "80" } });
    name.addEventListener("input", () => { app.formationName = name.value; });
    const confirm = (): void => {
      openDialog<boolean>({ title: "Confirm this deployment?", size: "narrow",
        body: h("p", { text: `Your ${app.army?.label ?? "army"} and its arrangement are locked after confirmation. Both are revealed together, then planning begins.` }),
        actions: [{ label: "Confirm deployment", kind: "primary", run: async () => { await app.confirmDeployment(); return true; } }] });
    };
    blocks.push(h("section", { class: "card flat formation-editor" }, h("h3", { text: "Opening formation" }),
      h("p", { class: "small", text: `Choose your army of ${cap} pieces (2 to 7 Scouts, at least 1 Warden, the Strategos${catalog?.cavalry ? " and, in this match, up to 2 Cavalry" : ""}), then a formation or your own arrangement. Select a piece and another home-${(catalog?.rows ?? 1) > 1 ? "area" : "rank"} tile to swap them; dragging and keyboard selection work too. The opponent's army and arrangement stay hidden until both confirm.` }),
      labelled("Army", armySelect, { hint: "Wardens are worth more than Scouts in material and core points, but they reach less far. Classic is 6 Scouts and the rest Wardens." + (catalog?.cavalry ? " Cavalry are worth 2 as material and 0 on the core, and reach 3 tiles straight or 2 diagonally." : "") }), labelled("Formation", select), h("p", { class: "small", attrs: { role: "status", "aria-live": "polite" }, text: app.deploymentProblem ?? "Valid deployment: all nine pieces are on the home rank." }),
      h("div", { class: "actions" },
        h("button", { class: "btn", type: "button", text: "Reset to Classic formation", disabled: !app.canDeploy, on: { click: () => app.chooseFormation("classic") } }),
        h("button", { class: "btn primary", type: "button", text: "Confirm deployment", disabled: !app.canDeploy || !!app.deploymentProblem, on: { click: confirm } })),
      labelled("Custom formation name", name), h("div", { class: "actions" },
        h("button", { class: "btn", type: "button", text: "Save / update", disabled: !app.canDeploy || !!app.deploymentProblem, on: { click: () => void app.saveFormation() } }),
        h("button", { class: "btn", type: "button", text: "Rename and save", disabled: !app.canDeploy || !app.formationPrevious || !!app.deploymentProblem, on: { click: () => void app.saveFormation(true) } }))));
  } else if (m && app.human && m.phase !== "over") {
    const need = app.viewer !== null ? m.required[app.viewer] : { min: 1, max: m?.rules.movesPerTurn ?? app.boot.rules.movesPerTurn };
    const problem = planProblem(app.draft.moves, need);
    const ready = problem === null;
    blocks.push(h("section", { class: "card flat" }, h("h3", { class: "cap-title", text: "Your plan" }),
      h("p", { class: "small", text: app.myPlanSent ? "Plan locked in. Waiting for the turn to be played." : `${app.draft.movementCount} of ${need.max} movements in ${app.draft.length} of ${m.rules.movesPerTurn} execution slots${need.min > 1 ? ` · every piece must move (${need.min})` : ""}. Moves are played in slot order; the other side's plan stays hidden until the turn is played.` }),
      actions));
    if (problem && !app.myPlanSent) blocks.push(h("p", { class: "small plan-feedback", attrs: { role: "status", "aria-live": "polite" }, text: problem }));
    add(
      h("button", { class: "btn primary", type: "button", text: "Lock in plan", disabled: !app.canPlan || !ready, on: { click: () => void app.sendPlan() } }),
      h("button", { class: "btn", type: "button", text: "Clear", disabled: !app.canPlan || app.draft.length === 0, on: { click: () => { app.draft.clear(); app.selected = null; app.changed(); } } }),
      m.rules.tacticalDelays ? h("button", { class: "btn", type: "button", text: "⏳ Insert Delay", attrs: { title: "Use one slot without moving. Later orders keep their slots. Reorder or remove this action in the timeline." },
        disabled: !app.canPlan || app.draft.full() || app.draft.length === 0 || app.draft.moves.some((mv) => mv.action === "delay") || (m.rules.maxDelays ?? 1) === 0,
        on: { click: () => { app.draft.insertDelay(); app.changed(); } } }) : null,
      h("button", { class: "btn", type: "button", text: "Ask SLAI for advice", disabled: !app.canPlan || !app.boot.slai.available, on: { click: () => void app.askAdvice() } }),
      app.advice ? h("button", { class: "btn", type: "button", text: "Use that plan", disabled: !app.canPlan, on: { click: () => app.useAdvice() } }) : null,
      h("button", { class: "btn danger", type: "button", text: "Resign", disabled: app.busy || app.playing, on: { click: () => confirmResign(app) } }));
  } else if (m && !app.human && m.phase !== "over") {
    blocks.push(h("section", { class: "card flat" }, h("h3", { class: "cap-title", text: "Watching" }),
      h("p", { class: "small", text: "No person at this table. Step one turn at a time, or let the game run to the end." }), actions));
    add(
      h("button", { class: "btn primary", type: "button", text: "Play next turn", disabled: app.busy || app.playing || app.autoplay, on: { click: () => void app.step() } }),
      h("button", { class: "btn", type: "button", text: app.autoplay ? "Pause" : "Play to the end", disabled: app.playing && !app.autoplay, on: { click: () => void app.autoRun() } }));
  } else if (!m) {
    blocks.push(h("section", { class: "card flat" }, h("p", { class: "small", text: "Start a game to play." }), h("div", { class: "actions" },
      h("button", { class: "btn primary", type: "button", text: "New game", on: { click: () => newGameDialog(app) } }))));
  } else {
    blocks.push(h("section", { class: "card flat" }, h("div", { class: "actions" },
      h("button", { class: "btn primary", type: "button", text: "New game", on: { click: () => newGameDialog(app) } }),
      h("button", { class: "btn", type: "button", text: "Review the game", disabled: app.history.length === 0, on: { click: () => app.setReview(Math.max(0, app.history.length - 1)) } }))));
  }

  const lines = logLines(app);
  const log = h("div", { class: "log", attrs: { role: "log", "aria-live": "off", tabindex: "0", "aria-label": "Game log" } }, lines.length ? lines.map((l) => h("div", { class: l.startsWith("Turn") ? "turn-line" : "", text: l })) : h("div", { class: "muted", text: "Nothing has happened yet." }));
  blocks.push(h("section", { class: "logbox" }, h("h3", { class: "cap-title", text: "System log" }), log));
  root.replaceChildren(...blocks);
  log.scrollTop = log.scrollHeight;
}

function confirmResign(app: App): void {
  if (!app.prefBool("confirm_resign")) { void app.resign(); return; }
  openDialog<boolean>({ title: "Resign this game?", size: "narrow", body: h("p", { text: "The other side wins. This cannot be undone." }),
    actions: [{ label: "Resign", kind: "danger", run: () => { void app.resign(); return true; } }], cancelLabel: "Keep playing" });
}

// ---------------------------------------------------------------------------------------------------------------------------------------- right column
const TABS: Array<{ id: Tab; label: string }> = [{ id: "slai", label: "SLAI" }, { id: "scoreboard", label: "Scoreboard" }, { id: "games", label: "Games" }, { id: "settings", label: "Settings" }];

export function renderSide(app: App, root: HTMLElement): void {
  root.classList.toggle("hidden", app.sidebarHidden);
  const tabs = h("div", { class: "seg tabs", attrs: { role: "tablist" } }, TABS.map((t) => h("button", {
    type: "button", text: t.label, attrs: { role: "tab", "aria-selected": String(app.tab === t.id), "aria-pressed": String(app.tab === t.id) },
    on: { click: () => { app.tab = t.id; if (t.id === "games") void app.refreshGames(); app.changed(); } } })));
  const body = h("div", { class: "sidebody" });
  if (app.tab === "slai") slaiPanel(app, body);
  else if (app.tab === "scoreboard") scoreboardPanel(app, body);
  else if (app.tab === "games") gamesPanel(app, body);
  else settingsPanel(app, body);
  const kept = root.querySelector(".sidebody")?.scrollTop ?? 0;
  root.replaceChildren(tabs, body);
  body.scrollTop = kept;                                                            // a re-render (every slot of a playback) must not jump the panel back to the top
}

function kv(rows: Array<[string, string | HTMLElement | null | undefined]>): HTMLElement {
  return h("dl", { class: "kv" }, rows.filter((r) => r[1] !== null && r[1] !== undefined).flatMap(([k, v]) => [h("dt", { text: k }), h("dd", {}, v as string | HTMLElement)]));
}

function stagesList(stages: Record<string, string> | undefined): HTMLElement | null {
  if (!stages) return null;
  return h("ul", { class: "stages" }, Object.entries(stages).map(([name, how]) => h("li", { class: how.startsWith("real") ? "real" : how === "off" ? "off" : "lite" }, h("b", { text: name }), h("span", { text: how }))));
}

function explanationCard(app: App, e: Explanation, title: string): HTMLElement {
  const style = app.boot.styles.find((s) => s.key === e.style)?.label ?? e.styleLabel ?? e.style ?? "–";
  const label = (key: string | undefined | null): string => app.boot.styles.find((s) => s.key === key)?.label ?? key ?? "–";
  const card = h("section", { class: "card flat reasoning" }, h("h3", { class: "cap-title", text: title }));
  card.append(kv([
    ["Style", h("b", { text: style })],
    ["Learner", e.learner ? `${e.learner.mode}${e.learner.used ? ` · chose ${label(e.learnerChose)}${e.learner.probability !== undefined ? ` (${pct(e.learner.probability)})` : ""}` : " · not used"}` : "–"],
    ["Position", (e.tags ?? []).join(", ") || "–"],
    ["Thinking time", e.ms !== undefined ? `${Math.round(e.ms)} ms` : "–"],
  ]));
  if (e.tactics?.length) card.append(h("div", { class: "block" }, h("h4", { text: "Tactics consulted (governed knowledge)" }), h("ul", { class: "plain" }, e.tactics.slice(0, 3).map((t) => h("li", { text: t.note })))));
  if (e.opponent) {
    const o = e.opponent;
    card.append(h("div", { class: "block" }, h("h4", { text: `Reading the opponent (${o.key}${o.ruleSet ? ` · rule set ${o.ruleSet}` : ""})` }), kv([
      ["Likely style", `${label(o.likelyStyle)} · confidence ${pct(o.confidence)}`],
      ["Games / turns seen", `${o.games} / ${o.turnsSeen}`],
      ["Forecast hit rate", o.forecastTotal ? `${o.forecastHits} of ${o.forecastTotal}` : "no forecasts yet"],
      o.calibration ? ["Forecast calibration", `sharpness ×${num(o.calibration.beta)} · Brier ${num(o.calibration.brier, 3)} (raw ${num(o.calibration.brierRaw, 3)}) · ${o.shifts ?? 0} change${o.shifts === 1 ? "" : "s"} of habit detected`] : ["Forecast calibration", "–"],
      ["Aggression · core · defence", `${pct(o.features["aggression"])} · ${pct(o.features["core_pref"])} · ${pct(o.features["defence"])}`],
    ])));
  }
  if (e.search) card.append(h("div", { class: "block" }, h("h4", { text: "Search (a sample of the opponent's possible plans)" }), kv(searchRows(e.search))));
  if (e.plan) card.append(h("div", { class: "block" }, h("h4", { text: "Chosen plan" }), kv(planRows(e.plan))));
  if (e.alternatives?.length) card.append(h("div", { class: "block" }, h("h4", { text: "Alternatives weighed" }), h("table", { class: "mini-table" },
    h("thead", {}, h("tr", {}, ["Style", "Value", "Worst", "Risk"].map((t) => h("th", { text: t })))),
    h("tbody", {}, e.alternatives.slice(0, 5).map((a) => h("tr", {}, h("td", { text: label(a.style) }), h("td", { text: num(a.value) }), h("td", { text: num(a.worst) }), h("td", { text: pct(a.risk) })))))));
  if (e.risk) card.append(h("p", { class: "small muted", text: `Risk second opinion: ${e.risk}` }));
  const stages = stagesList(e.stages);
  if (stages) card.append(h("div", { class: "block" }, h("h4", { text: "What actually ran" }), stages));
  return card;
}

function slaiPanel(app: App, body: HTMLElement): void {
  if (!app.boot.slai.available) { body.append(h("p", { class: "muted", text: "The SLAI player is not available here. Start Chronos from inside the SLAI folder, or run --check." })); return; }
  if (app.advice) body.append(h("div", { class: "advice" }, explanationCard(app, app.advice.explanation, "Advice for your next plan (nothing is learned from it)")));
  const last = [...app.decisions].reverse().find((d) => d.kind === "slai" && d.explanation);
  if (app.prefBool("show_reasoning")) {
    if (last?.explanation) body.append(explanationCard(app, last.explanation, `SLAI's last decision (turn ${last.turn})`));
    else if (!app.advice) body.append(h("p", { class: "muted", text: "SLAI's reasoning appears here once it has played a turn. It is shown only after the turn, never before." }));
  }
  const s = app.slai;
  const learning = s?.learning;
  const card = h("section", { class: "card flat" }, h("h3", { class: "cap-title", text: "Learning" }));
  const mode = (app.prefs.learning ?? "off") as Learning;
  card.append(h("div", { class: "seg", attrs: { role: "group", "aria-label": "Learning mode" } }, (["off", "evaluate", "train"] as Learning[]).map((k) => h("button", {
    type: "button", text: k === "off" ? "Off" : k === "evaluate" ? "Evaluate" : "Train", attrs: { "aria-pressed": String(mode === k), title: k === "off" ? "Play without recording" : k === "evaluate" ? "Record and score, never change the policy" : "Learn from every finished game" },
    on: { click: () => { void api.setLearning(k).then(() => app.savePrefs({ learning: k })).catch((e) => app.fail(e)); } } }))));
  if (learning?.available && learning.head && learning.pipeline) {
    const hd = learning.head, pl = learning.pipeline;
    card.append(kv([
      ["Policy", hd.policyId.replace("chronos.style-residual-softmax-reinforce-", "residual softmax · ")],
      ["Training step", String(hd.trainingStep)], ["Games finished", String(pl.episodesFinished)], ["Decisions recorded", String(pl.decisionsRecorded)],
      ["Optimiser steps", String(pl.optimizerSteps)], ["Parameters changed", pl.parametersChanged ? "yes" : "not yet"], ["Checkpoints saved / restored", `${pl.checkpointsSaved} / ${pl.checkpointsRestored}`],
      ["Last update", hd.lastUpdate.updated ? `applied · mean return ${num(hd.lastUpdate.mean_return)}` : hd.lastUpdate.skip_reason ?? "none yet"]]));
    card.append(h("button", { class: "btn small", type: "button", text: "Save now", on: { click: () => void api.flushLearning().then(() => { toast("Learning state saved.", { kind: "ok" }); void app.refreshSlai(); }).catch((e) => app.fail(e)) } }));
  } else card.append(h("p", { class: "small muted", text: learning?.error ? `Learning is unavailable: ${learning.error}` : mode === "off" ? "Learning is off: games are not recorded." : "Learning is not active." }));
  body.append(card);

  const agents = s?.agents;
  if (agents) body.append(h("section", { class: "card flat" }, h("h3", { class: "cap-title", text: `SLAI agents (${agents.ready} of ${agents.total} ready)` }),
    h("ul", { class: "agents" }, Object.entries(agents.agents).map(([name, a]: [string, AgentStatus]) => h("li", { class: a.state === "ready" ? "real" : "lite" },
      h("b", { text: a.label || name }), h("span", { text: a.state }), a.error ? h("small", { class: "muted", text: a.error }) : h("small", { class: "muted", text: `${a.calls} calls · ${a.failures} failed · ${a.timeouts} timed out` })))),
    h("p", { class: "small muted", text: `Planning masked ${agents.planning.stylesMasked} styles · Risk opinions ${agents.risk.verdicts}, vetoes ${agents.risk.vetoes}` })));
  if (agents) learningLoops(body, s, agents);
  if (s?.tactics) body.append(h("p", { class: "small muted", text: `Knowledge: ${s.tactics.tactics} tactics in the governed repository${s.tactics.opened ? "" : " (not opened: using the built-in library)"}, ${s.tactics.searches} searches.` }));
}

const checkLine = (c: IndependentCheck | undefined): string => !c ? "not run yet" : c.status === "checked"
  ? `${(c.verdict ?? "").replace(/_/g, " ")} · ${c.cases} cases from ${c.games} games${c.errorRatio != null ? ` · error ratio ${num(c.errorRatio, 3)}` : ""}${c.violations ? ` · ${c.violations} bound violations` : ""}`
  : `not checked (${c.reason ?? "unavailable"})`;

/** Predicting, adapting, control and independent evaluation of the SLAI player, each with the evidence it has so far (and what it does not show). */
function learningLoops(body: HTMLElement, s: SlaiStatus | null | undefined, agents: BridgeStatus): void {
  const p = agents.prediction;
  if (p) {
    const skill = p.skill === null ? "no reconciled forecasts yet" : p.skill > 0.02 ? `better than "nothing changes" by ${pct(p.skill)}` : p.skill < -0.02 ? `worse than "nothing changes" by ${pct(-p.skill)}` : `no better than "nothing changes"`;
    body.append(h("section", { class: "card flat" }, h("h3", { class: "cap-title", text: "Predicting (advisory, never steers a move)" }), kv([
      ["Points margin, 2 turns ahead", `${p.cases} answered forecasts from ${p.games} games · ${skill}`],
      ["Mean error · baseline", `${num(p.mae, 3)} · ${num(p.baselineMae, 3)}`],
      ["Agent answers", `${p.issued} issued · ${p.limited} limited · ${p.abstained} abstained · ${p.baselineOnly} baseline only`],
      ["Models chosen", Object.entries(p.models).map(([k, v]) => `${k} ${v}`).join(", ") || "–"],
      ["Independent check", checkLine(agents.checks?.["forecast"])]])));
  }
  const live = Object.values(s?.control ?? {});
  const control = agents.checks?.["control"];
  if (live.length || control) {
    const g = live.at(-1);
    body.append(h("section", { class: "card flat" }, h("h3", { class: "cap-title", text: "Control (search effort)" }), kv([
      g ? ["Effort now", `${pct(g.scale)} of the configured search · load ${pct(g.load)} of the time box (target ${pct(g.target)})`] : null,
      g ? ["Decisions · cut short", `${g.decisions} · ${g.cuts}`] : null,
      ["Independent check", checkLine(control)]].filter((r): r is [string, string] => r !== null))));
  }
  const d = Object.entries(s?.deployment ?? {});
  if (d.length) body.append(h("section", { class: "card flat" }, h("h3", { class: "cap-title", text: "Deployment (army and formation)" }),
    kv(d.map(([seat, v]): [string, string] => [`Seat ${Number(seat) + 1}`, `${v.scouts} Scouts${v.cavalry ? ` · ${v.cavalry} Cavalry` : ""} · ${v.formation.replace(/_/g, " ")} · prior ${num(v.prior)} · score ${num(v.score)} · ${v.gamesRecorded} games recorded against this opponent`]))));
}

function scoreboardPanel(app: App, body: HTMLElement): void {
  const sb = app.games?.scoreboard;
  if (!sb || sb.games === 0) { body.append(h("p", { class: "muted", text: "No completed matches yet." })); return; }
  body.append(h("p", { class: "small muted", text: `${sb.games} finished game${sb.games === 1 ? "" : "s"}` }),
    h("table", { class: "mini-table wide" }, h("thead", {}, h("tr", {}, ["Match-up", "Games", "Wins", "Draws", "Turns"].map((t) => h("th", { text: t })))),
      h("tbody", {}, sb.groups.map((g) => h("tr", {}, h("td", { text: g.a === g.b ? g.a : `${g.a} v ${g.b}` }), h("td", { text: String(g.games) }), h("td", { text: g.a === g.b ? String(g.winsA + g.winsB) : `${g.winsA}–${g.winsB}` }), h("td", { text: String(g.draws) }), h("td", { text: String(g.avgTurns) }))))));
}

function gamesPanel(app: App, body: HTMLElement): void {
  const list = app.games?.matches ?? [];
  if (!list.length) { body.append(h("p", { class: "muted", text: "No saved games." })); return; }
  body.append(h("ul", { class: "games" }, list.map((g) => h("li", { class: g.id === app.match?.id ? "current" : "" },
    h("div", { class: "grow" }, h("b", { text: g.modeLabel }), h("small", { class: "muted", text: `${g.size}×${g.size} · ${g.turns} turns · ${g.phase === "over" ? (g.winner === null ? "draw" : `${SIDE_NAME[g.winner]} won (${reasonText(g.reason ?? "")})`) : "in progress"}` })),
    h("button", { class: "textbtn", type: "button", text: g.phase === "over" ? "Replay" : "Resume", on: { click: () => void app.select(g.id) } }),
    h("button", { class: "iconbtn tiny", type: "button", disabled: g.phase !== "over", attrs: { "aria-label": "Export this game", title: "Completed matches can be exported; unfinished games are saved privately." }, on: { click: () => void api.exportGame(g.id).then(({ blob, filename }) => saveBlob(blob, filename)).catch((e) => app.fail(e)) } }, glyph("download")),
    h("button", { class: "iconbtn tiny", type: "button", attrs: { "aria-label": "Delete this game" }, on: { click: () => void app.remove(g.id) } }, glyph("trash"))))));
}

/** The switches for how the board looks: flat or 3D, and the Dark or Rulebook models. ``reset`` (3D only) turns the camera back to its starting view. */
export function boardSwitches(app: App, reset?: () => void): HTMLElement {
  const seg = (label: string, items: Array<{ key: string; text: string; off?: string }>, current: string, pick: (key: string) => void): HTMLElement =>
    h("div", { class: "seg", attrs: { role: "group", "aria-label": label } }, items.map((it) => h("button", {
      type: "button", text: it.text, disabled: !!it.off, attrs: { "aria-pressed": String(current === it.key), title: it.off ?? "" }, on: { click: () => pick(it.key) },
    })));
  const off = !app.webgl ? "This browser cannot draw 3D (WebGL 2 is missing)." : app.boot.models?.available === false ? "The 3D models are not available." : undefined;
  const view = seg("Board view", [{ key: "2d", text: "2D" }, { key: "3d", text: "3D", ...(off ? { off } : {}) }], app.view, (k) => void app.setView(k as "2d" | "3d"));
  const style = seg("Board style", BOARD_STYLES.map((b) => ({ key: b.key, text: b.label })), app.boardStyle, (k) => void app.setBoardStyle(k as "dark" | "rulebook"));
  return h("div", { class: "viewbar" }, view, style, app.view === "3d" && reset ? h("button", { class: "btn small", type: "button", text: "Reset view", attrs: { title: "Turn the camera back to the starting view (0)" }, on: { click: reset } }) : null);
}

function settingsPanel(app: App, body: HTMLElement): void {
  const p = app.prefs;
  const appearance: Appearance = { theme: (p.theme as Appearance["theme"]) ?? "dark", scale: typeof p.scale === "number" ? p.scale : 1, motion: (p.motion as Appearance["motion"]) ?? "system" };
  const toggle = (label: string, key: string, hint?: string): HTMLElement => {
    const box = h("input", { type: "checkbox", checked: p[key] === true, on: { change: () => void app.savePrefs({ [key]: box.checked }) } });
    return h("label", { class: "switch" }, box, h("span", { text: label }), hint ? h("small", { class: "muted", text: hint }) : null);
  };
  const think = h("div", { class: "seg", attrs: { role: "group", "aria-label": "SLAI thinking time" } }, ["quick", "normal", "deep"].map((k) => h("button", { type: "button", text: k, attrs: { "aria-pressed": String(p.think === k) }, on: { click: () => void app.savePrefs({ think: k }) } })));
  const speed = h("input", { type: "range", min: "150", max: "2500", step: "50", value: String(app.prefNum("playback_ms", 650)), on: { change: () => void app.savePrefs({ playback_ms: Number(speed.value) }) } });
  body.append(
    appearanceControls(appearance, (next) => void app.savePrefs({ theme: next.theme, scale: next.scale, motion: next.motion })),
    labelled("Board", boardSwitches(app), { hint: "3D tilts the board 30 degrees with the opponent on the far, raised edge. Drag with the right button to turn it, scroll to zoom." }),
    toggle("Show S / W / C / K on the pieces", "piece_labels", "Scout, Warden, Strategos (C) or Cavalry (K), in both views."),
    labelled("SLAI thinking time", think, { hint: "How long it may search before it must answer. Deeper means stronger and slower." }),
    labelled("Turn playback speed (ms per slot)", speed),
    toggle("Show SLAI's reasoning after each turn", "show_reasoning"),
    toggle("Show tiles the enemy threatens", "show_threats", "Public information only."),
    toggle("Ask before resigning", "confirm_resign"),
    h("div", { class: "block" }, h("h4", { text: "What SLAI has learned about opponents" }),
      h("p", { class: "small muted", text: "It keeps a model of each kind of opponent (a person, each NPC level) for each rule configuration (moves per turn, delays) and refines it every turn." }),
      h("div", { class: "actions" },
        h("button", { class: "btn small", type: "button", text: "Forget opponent models", on: { click: () => void api.forgetOpponents().then(() => toast("Opponent models cleared.", { kind: "ok" })).catch((e) => app.fail(e)) } }),
        h("button", { class: "btn small", type: "button", text: "Back up my games", on: { click: () => void api.backup().then(() => toast("Backup written.", { kind: "ok" })).catch((e) => app.fail(e)) } }))),
    h("p", { class: "small muted", text: `Data folder: ${app.boot.storage.dataDir}` }),
  );
}
