/** The dialogs: starting a game, the secret continue/stop choice, and the end of a game. */
import { h, labelled } from "../../../tools/web/src/dom.js";
import { openDialog } from "../../../tools/web/src/ui.js";
import type { App } from "./app.js";
import { SIDE_NAME, reasonText } from "./logic.js";
import type { ModeKey, Side } from "./types.js";

const MODE_HELP: Record<ModeKey, string> = {
  "player-slai": "You plan your turns; the SLAI player reads you, searches and learns.",
  "npc-slai": "Watch the SLAI player take on a scripted opponent. Good for seeing how it adapts.",
  "player-npc": "You against a scripted opponent, from Rookie to Veteran.",
  "slai-slai": "Two SLAI seats select formations independently and plan simultaneously.",
};

function segmented<T extends string>(label: string, options: Array<{ value: T; text: string; hint?: string }>, current: T, onChange: (value: T) => void): HTMLElement {
  const buttons: HTMLButtonElement[] = options.map((o) => h("button", {
    type: "button", text: o.text, attrs: { "aria-pressed": String(o.value === current), title: o.hint }, on: { click: () => { for (const [i, b] of buttons.entries()) b.setAttribute("aria-pressed", String(options[i]?.value === o.value)); onChange(o.value); } },
  }));
  return h("div", { class: "field" }, h("span", { class: "label", text: label }), h("div", { class: "seg", attrs: { role: "group", "aria-label": label } }, buttons));
}

export function newGameDialog(app: App): void {
  const p = app.prefs;
  let mode = p.mode;
  let side: Side = p.side === 1 ? 1 : 0;
  let level = p.npc_level;
  const sizeSelect = h("select", { class: "input", on: {} }, app.boot.sizes.map((n) => h("option", { value: String(n), text: `${n} × ${n}`, selected: n === p.size })));
  const levelSelect = h("select", { class: "input" }, app.boot.npcLevels.map((l) => h("option", { value: l.key, text: l.label, selected: l.key === level })));
  const slots = h("select", { class: "input", attrs: { "aria-label": "Movement slots per turn" } }, (app.boot.rules.movementLimits ?? [3, 4, 5, 6]).map((n) => h("option", { value: String(n), text: `${n} slots`, selected: n === app.boot.rules.movesPerTurn })));
  const delays = h("input", { type: "checkbox", checked: app.boot.rules.tacticalDelays ?? false, attrs: { "aria-label": "Enable tactical delays" } });
  const cavalry = h("input", { type: "checkbox", checked: false, attrs: { "aria-label": "Enable Cavalry" } });          // off unless chosen, for every game
  const cavalryField = h("div");
  const onBoard = (): void => {
    const size = Number(sizeSelect.value);
    const board = app.boot.boards.find((b) => b.size === size);
    const allowed = board?.cavalry === true;
    cavalry.disabled = !allowed;
    if (!allowed) cavalry.checked = false;                                            // a board without Cavalry cannot keep the option
    cavalryField.replaceChildren(labelled("Cavalry", cavalry, { hint: allowed ? "Optional extra piece: up to 2 per side, worth 2 as material, 0 on the core, reaching 3 tiles straight or 2 diagonally across friends but never across enemies." : "Cavalry is available on 13 × 13 and 15 × 15 boards only." }));
  };
  sizeSelect.addEventListener("change", onBoard);
  onBoard();
  levelSelect.addEventListener("change", () => { level = levelSelect.value; });
  const help = h("p", { class: "muted", text: MODE_HELP[mode] });
  const sideField = h("div");
  const levelField = h("div");
  const refresh = (): void => {
    help.textContent = MODE_HELP[mode];
    sideField.replaceChildren(mode === "npc-slai" ? segmented<"0" | "1">("SLAI plays", [{ value: "0", text: "Player 1 (top)" }, { value: "1", text: "Player 2 (bottom)" }], String(side) as "0" | "1", (v) => { side = v === "1" ? 1 : 0; })
      : segmented<"0" | "1">("You play", [{ value: "0", text: "Player 1 (blue)" }, { value: "1", text: "Player 2 (white)" }], String(side) as "0" | "1", (v) => { side = v === "1" ? 1 : 0; }));
    if (mode === "slai-slai") sideField.replaceChildren(h("p", { class: "muted", text: "Both seats are controlled by SLAI." }));
    levelField.replaceChildren(mode === "player-slai" || mode === "slai-slai" ? h("span") : labelled(mode === "npc-slai" ? "Scripted opponent" : "Computer opponent", levelSelect, { hint: app.boot.npcLevels.find((l) => l.key === level)?.blurb }));
  };
  const modes = segmented<ModeKey>("Game", app.boot.modes.map((m) => ({ value: m.key, text: m.label })), mode, (v) => { mode = v; refresh(); });
  refresh();
  openDialog<boolean>({
    title: "New game", eyebrow: "Chronos", size: "narrow",
    body: h("div", { css: { display: "grid", gap: "1rem" } }, modes, help, sideField, levelField,
      labelled("Board", sizeSelect, { hint: "9 × 9: 9 pieces per side; 11 × 11: 11; 13 × 13: 13; 15 × 15: 30 on two home rows. You choose your army (2 to 7 Scouts, the rest Wardens, one Strategos) when you deploy." }),
      cavalryField,
      labelled("Maximum execution slots", slots, { hint: "Shared by both players and fixed for the match. Each piece moves at most once per turn." }),
      labelled("Tactical delays", delays, { hint: "Optional: one empty execution slot before a later movement. A delay uses a slot and never replaces mandatory movements." })),
    actions: [{
      label: "Start", kind: "primary", run: async () => {
        await app.newGame({ mode, side, npcLevel: level, size: Number(sizeSelect.value), movesPerTurn: Number(slots.value), tacticalDelays: delays.checked, cavalry: cavalry.checked });
        return true;
      },
    }],
  });
}

/** The secret decision after both Strategoi fell in the same slot. The other side cannot see this choice until both are made. */
export function choiceDialog(app: App): void {
  const m = app.match;
  if (!m || app.viewer === null) return;
  const dlg = openDialog<"continue" | "stop">({
    title: "Both Strategoi have fallen", eyebrow: "Secret choice", size: "narrow", noCancel: true,
    body: h("div", { css: { display: "grid", gap: ".8rem" } },
      h("p", { text: "Both Strategoi were eliminated in the same slot. Each side now chooses in secret, and the choices are revealed together." }),
      h("ul", { class: "plain" },
        h("li", { text: "Both continue: the turn goes on, and a wipe-out from here on is a draw." }),
        h("li", { text: "Both stop: the game is a draw." }),
        h("li", { text: "One stops: the side that continues wins." })),
      h("p", { class: "muted", text: m.board.points[app.viewer] > m.board.points[app.viewer === 0 ? 1 : 0] ? "You are ahead on core points." : m.board.points[app.viewer] < m.board.points[app.viewer === 0 ? 1 : 0] ? "You are behind on core points." : "Core points are level." })),
    actions: [
      { label: "Stop", run: () => "stop" as const },
      { label: "Continue", kind: "primary", run: () => "continue" as const },
    ],
  });
  void dlg.result.then((choice) => { if (choice) void app.sendChoice(choice); });
}

export function gameOverDialog(app: App): void {
  const m = app.match;
  if (!m || !m.outcome) return;
  const o = m.outcome;
  const you = app.viewer;
  const headline = o.kind === "draw" ? "It's a draw" : you === null ? `${SIDE_NAME[o.winner as Side]} wins` : o.winner === you ? "You win" : "You lose";
  const learning = app.decisions.filter((d) => d.kind === "learning").pop();
  const trained = learning?.learning?.head?.updated;
  const swappable = m.mode !== "slai-slai";                       // there is a seat to swap: yours, or the one the SLAI player watches from
  openDialog<boolean>({
    title: headline, eyebrow: "Game over", size: "narrow", noCancel: true, cancelLabel: "Close",
    body: h("div", { css: { display: "grid", gap: ".7rem" } },
      h("p", { text: `${o.detail || reasonText(o.reason, m.rules.winPoints)}` }),
      h("div", { class: "result-grid" },
        h("span", { class: "muted", text: "Core points" }), h("b", { text: `P1 ${m.board.points[0]} · P2 ${m.board.points[1]}` }),
        h("span", { class: "muted", text: "Turns played" }), h("b", { text: String(m.turns) }),
        h("span", { class: "muted", text: "Reason" }), h("b", { text: reasonText(o.reason, m.rules.winPoints) }),
        learning ? h("span", { class: "muted", text: "SLAI learned" }) : null,
        learning ? h("b", { text: trained ? "Its policy was updated from this game." : "This game is recorded; the policy waits for more games before it updates." }) : null)),
    actions: [
      { label: "Review", run: () => { app.setReview(Math.max(0, app.history.length - 1)); return true; } },
      { label: "New game", run: () => { window.setTimeout(() => newGameDialog(app), 0); return true; } },
      ...(swappable ? [{ label: "Play again, swap sides", run: () => { void app.playAgain(true); return true; } }] : []),
      { label: "Play again", kind: "primary" as const, run: () => { void app.playAgain(false); return true; } },
    ],
  });
}
