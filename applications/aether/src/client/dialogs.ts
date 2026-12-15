/** Match setup and options, and the choice a corner square needs when shifting (shared dialog and menu). */
import { h, labelled } from "../../../tools/web/src/dom.js";
import { openDialog, openMenu } from "../../../tools/web/src/ui.js";
import type { App } from "./app.js";
import { modeNeedsSlai, SHIFT_ARROW, squareName } from "./logic.js";
import type { Mode, Prefs, ShiftOption, Side } from "./types.js";

type Choice<T extends string> = ReadonlyArray<readonly [T, string]>;

function picker<T extends string>(choices: Choice<T>, value: T): HTMLSelectElement {
  const select = h("select", {}, choices.map(([key, label]) => h("option", { value: key, text: label })));
  select.value = value;
  return select;
}

export function optionsDialog(app: App): void {
  const p = app.prefs;
  const modes = app.boot.modes.map((m) => [m.key, m.label] as const);
  const mode = picker<string>(modes, app.slaiAvailable ? p.mode : "player-npc");
  for (const option of Array.from(mode.options)) option.disabled = !app.slaiAvailable && modeNeedsSlai(option.value as Mode);
  const side = picker<string>([["1", "Red Architect (top)"], ["2", "Blue Architect (bottom)"]], String(p.side));
  const first = picker<string>([["1", "Red Architect"], ["2", "Blue Architect"]], String(p.first));
  const level = picker<string>(app.boot.npcLevels.map((l) => [l.key, l.label] as const), p.npc_level);
  const think = picker<string>([["quick", "Quick (about half a second)"], ["normal", "Normal (about a second)"], ["deep", "Deep (up to a few seconds)"]], p.think);
  const learning = picker<string>([["train", "Learn from finished matches"], ["evaluate", "Use what it learned, change nothing"], ["off", "Off: search and reasoning only"]], p.learning);
  const speed = h("input", { type: "range", min: "150", max: "3000", step: "50", value: String(p.step_ms) });
  const targets = h("input", { type: "checkbox", checked: p.show_targets });
  const reasons = h("input", { type: "checkbox", checked: p.show_reasoning });
  const sideField = labelled("Your colour", side);
  const levelField = labelled("NPC level", level);
  const sync = (): void => {
    const label = sideField.querySelector("label");
    if (label) label.textContent = mode.value === "npc-slai" ? "The NPC plays" : "Your colour";
    levelField.hidden = mode.value === "player-slai";
  };
  mode.addEventListener("change", sync);
  sync();
  const read = (): Partial<Prefs> => ({
    think: think.value, learning: learning.value as Prefs["learning"], step_ms: Number(speed.value), show_targets: targets.checked, show_reasoning: reasons.checked,
  });
  const match = (): { mode: Mode; side: Side; first: Side; npcLevel: string } => ({ mode: mode.value as Mode, side: Number(side.value) as Side, first: Number(first.value) as Side, npcLevel: level.value });
  openDialog<true>({
    title: "Match options",
    body: h("div", { class: "option-grid" },
      labelled("Mode", mode), sideField, labelled("Moves first", first), levelField,
      labelled("SLAI thinking time", think), labelled("SLAI learning", learning),
      labelled("Pause before each computer action", speed),
      h("label", { class: "field check" }, targets, h("span", { text: "Highlight where the chosen action can be used" })),
      h("label", { class: "field check" }, reasons, h("span", { text: "Write SLAI's reasons in the system log" })),
      h("p", { class: "muted", text: "Mode, colours, first move and NPC level apply when a new match starts. The rest applies at once." })),
    actions: [
      { label: "Save", run: async () => {
        const m = match();
        await app.savePrefs({ ...read(), mode: m.mode, side: m.side, first: m.first, npc_level: m.npcLevel });
        return true as const;
      } },
      { label: "Start new match", kind: "primary", run: async () => {
        await app.savePrefs(read());
        void app.restart(match());
        return true as const;
      } },
    ],
  });
}

export function shiftMenu(app: App, anchor: HTMLElement, cell: number, options: ShiftOption[]): void {
  openMenu(anchor, options.map((option) => {
    const across = option.direction === "left" || option.direction === "right";
    const line = across ? `row ${Math.floor(cell / 5) + 1}` : `column ${squareName(cell).charAt(0)}`;
    return { label: `${SHIFT_ARROW[option.direction]} Push ${line} ${option.direction}`, run: () => { void app.act("SHIFT", option.arg); } };
  }), { label: "Which way to push" });
}
