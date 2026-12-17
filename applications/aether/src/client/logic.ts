/** Pure presentation rules: what a square shows and says, which squares an action may be used on, how a match is summed up. No DOM, no server. */
import type { ActionKind, Cell, MatchView, Mode, ShiftOption, Side, TileType } from "./types.js";

export const SIDE_NAME: Record<Side, string> = { 1: "Red Architect", 2: "Blue Architect" };
export const SIDE_CLASS: Record<Side, "red" | "blue"> = { 1: "red", 2: "blue" };
export const ACTIONS: readonly ActionKind[] = ["PLACE", "SHIFT", "ROTATE", "ADVANCE", "ATTUNE"];
export const LOG_LINES = 22;

/** The v2.2 glyphs. Each is drawn for rotation 0 and turned with CSS; the T is ┳ (open east, south and west), which is what the tile connects. */
export const GLYPH: Record<TileType, string> = { STRAIGHT: "┃", CURVE: "┗", T_JUNCTION: "┳", CROSS: "╋" };
export const SHAPE_NAME: Record<TileType, string> = { STRAIGHT: "straight", CURVE: "curve", T_JUNCTION: "T junction", CROSS: "cross" };

export const ACTION_HELP: Record<ActionKind, string> = {
  PLACE: "Put the next tile on an empty square beside your architect or your paths.",
  SHIFT: "Click an edge square to push its row or column one step inward.",
  ROTATE: "Turn an unlocked tile a quarter turn clockwise.",
  ADVANCE: "Move your architect along a connected path.",
  ATTUNE: "Spend a resonator: lock the tile and make it yours. On a Power Well this captures it.",
};

export const squareName = (cell: number): string => `${"ABCDE"[cell % 5] ?? "?"}${Math.floor(cell / 5) + 1}`;

export function pips(left: number, total: number, full: string, empty: string): string {
  const have = Math.max(0, Math.min(total, left));
  return `${`${full} `.repeat(have)}${`${empty} `.repeat(total - have)}`.trim();
}
export const resonatorPips = (left: number): string => pips(left, 4, "●", "○");
export const wellPips = (held: number): string => pips(held, 3, "⚡", "·");

/** The squares the selected action may be used on, for the person to move. */
export function targetCells(match: MatchView, action: ActionKind | null): Set<number> {
  const targets = match.targets;
  if (!targets || !action) return new Set();
  return action === "SHIFT" ? new Set(targets.SHIFT.map((t) => t.cell)) : new Set(targets[action]);
}

/** The pushes an edge square offers (a corner offers two). */
export const shiftOptions = (match: MatchView, cell: number): ShiftOption[] => match.targets?.SHIFT.find((t) => t.cell === cell)?.options ?? [];
export const available = (match: MatchView, action: ActionKind): boolean => targetCells(match, action).size > 0;

/** Keep the chosen action while it can still be used; otherwise choose the first that can (in the order of the cards). */
export function keepSelection(match: MatchView, selected: ActionKind | null): ActionKind | null {
  if (!match.targets) return selected;
  if (selected && available(match, selected)) return selected;
  return ACTIONS.find((action) => available(match, action)) ?? null;
}

export const SHIFT_ARROW: Record<ShiftOption["direction"], string> = { up: "↑", down: "↓", left: "←", right: "→" };

/** What a screen reader (and the tooltip) says about one square. */
export function squareLabel(match: MatchView, cell: number): string {
  const tile: Cell | null = match.board[cell] ?? null;
  const parts: string[] = [squareName(cell)];
  if (match.wellSquares.includes(cell)) parts.push("Power Well");
  if (!tile) parts.push("empty");
  else {
    const sides = (["north", "east", "south", "west"] as const).filter((_, i) => tile.open[i]);
    parts.push(`${tile.color === "neutral" ? "grey" : tile.color} ${SHAPE_NAME[tile.type]}, open ${sides.join(", ")}`);
    if (tile.lock) parts.push(`locked by ${SIDE_NAME[tile.lock]}`);
  }
  for (const side of [1, 2] as const) if (match.positions[side - 1] === cell) parts.push(`${SIDE_NAME[side]} is here`);
  return parts.join(", ");
}

export function turnHeading(match: MatchView): { text: string; className: "red-turn" | "blue-turn" | "" } {
  if (match.over) {
    if (match.winner === 3) return { text: "Draw", className: "" };
    const winner = (match.winner ?? match.active) as Side;
    return { text: `${SIDE_NAME[winner]} wins`, className: `${SIDE_CLASS[winner]}-turn` };
  }
  return { text: `${SIDE_NAME[match.active]}'s Turn`, className: `${SIDE_CLASS[match.active]}-turn` };
}

export interface Endgame { headline: "VICTORY" | "DEFEAT" | "DRAW"; className: string; subtitle: string; winner: string }

/** As in v2.2, but from the point of view of whoever is at the screen; with nobody playing, the winner's side is celebrated. */
export function endgame(match: MatchView): Endgame {
  if (match.winner === 3 || match.winner === null) return { headline: "DRAW", className: "", subtitle: match.resultText, winner: "Neither Architect wins the match." };
  const winner = match.winner;
  const won = !match.hasPerson || winner === match.viewer;
  return { headline: won ? "VICTORY" : "DEFEAT", className: `winner-${SIDE_CLASS[winner]}`, subtitle: match.resultText, winner: `${SIDE_NAME[winner]} wins the match.` };
}

export const modeNeedsSlai = (mode: Mode): boolean => mode !== "player-npc";
export const hasSpectatorControls = (match: MatchView): boolean => !match.hasPerson;

/** The system log: newest first, the v2.2 number of lines. ``added`` is given in the order it happened. */
export function newestFirst<T>(lines: readonly T[], added: readonly T[], keep: number = LOG_LINES): T[] {
  return [...[...added].reverse(), ...lines].slice(0, keep);
}

export function percent(value: number | undefined): string { return typeof value === "number" && Number.isFinite(value) ? `${Math.round(value * 100)}%` : "-"; }

/** One line about why the SLAI player is playing this turn the way it is. */
export function thoughtLine(thought: { styleLabel: string; ms: number; conclusions: string[]; turnPlayed: { winning: boolean; handsOverTheMatch: boolean }; search: { overridden: boolean; vetoed: boolean } }): string {
  const why = thought.turnPlayed.winning ? "a winning turn" : thought.turnPlayed.handsOverTheMatch ? "no turn found that stops you" : thought.conclusions[0] ?? "";
  const guard = thought.search.vetoed ? ", after the risk veto" : thought.search.overridden ? ", after the guardrail" : "";
  return `SLAI: ${thought.styleLabel}${why ? ` (${why})` : ""}${guard}, ${Math.round(thought.ms)} ms.`;
}
