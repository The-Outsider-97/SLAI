import assert from "node:assert/strict";
import { test } from "node:test";
import { ACTIONS, endgame, GLYPH, keepSelection, newestFirst, resonatorPips, shiftOptions, squareLabel, squareName, targetCells, turnHeading, wellPips } from "../src/client/logic.js";
import type { MatchView, Targets } from "../src/client/types.js";

const empty = (): Targets => ({ PLACE: [], ROTATE: [], ADVANCE: [], ATTUNE: [], SHIFT: [] });

function match(patch: Partial<MatchView> = {}): MatchView {
  const board: MatchView["board"] = Array.from({ length: 25 }, () => null);
  board[2] = { type: "T_JUNCTION", rotation: 0, color: "red", lock: 1, open: [false, true, true, true] };
  return {
    id: "m", mode: "player-slai", modeLabel: "Player v. SLAI", seats: [], board, positions: [2, 22], wellSquares: [0, 4, 20, 24], active: 1, first: 2, actionsLeft: 2,
    turn: 2, maxTurns: 60, resonators: [3, 4], wells: [1, 0], upcoming: [], tilesLeft: 10, over: false, winner: null, reason: null, resultText: "In Progress",
    winPath: [], toMove: "player", targets: empty(), record: { turns: 2, rounds: 1, wells: { red: 1, blue: 0 }, winner: "In Progress", score: 0, points: 0 },
    viewer: 1, hasPerson: true, log: [], count: 0, created: 0, learning: null, thought: null, current: true, ...patch,
  };
}

test("squares are named like the server names them", () => {
  assert.equal(squareName(0), "A1");
  assert.equal(squareName(7), "C2");
  assert.equal(squareName(24), "E5");
});

test("the T glyph shows what the tile connects", () => {
  assert.equal(GLYPH.T_JUNCTION, "┳");
});

test("resonator and well pips keep the v2.2 look", () => {
  assert.equal(resonatorPips(3), "● ● ● ○");
  assert.equal(wellPips(1), "⚡ · ·");
  assert.equal(resonatorPips(0), "○ ○ ○ ○");
});

test("targets and shift options come from the server's list", () => {
  const targets = empty();
  targets.PLACE = [1, 3];
  targets.SHIFT = [{ cell: 0, options: [{ direction: "down", arg: 10 }, { direction: "right", arg: 0 }] }];
  const m = match({ targets });
  assert.deepEqual([...targetCells(m, "PLACE")], [1, 3]);
  assert.deepEqual([...targetCells(m, "SHIFT")], [0]);
  assert.equal(shiftOptions(m, 0).length, 2);
  assert.equal(targetCells(match({ targets: null }), "PLACE").size, 0);
});

test("the chosen action is kept while it can be used, else the first usable card is chosen", () => {
  const targets = empty();
  targets.ROTATE = [2];
  targets.ATTUNE = [2];
  const m = match({ targets });
  assert.equal(keepSelection(m, "ATTUNE"), "ATTUNE");
  assert.equal(keepSelection(m, "PLACE"), "ROTATE");
  assert.equal(keepSelection(match(), "PLACE"), null);
  assert.deepEqual(ACTIONS, ["PLACE", "SHIFT", "ROTATE", "ADVANCE", "ATTUNE"]);
});

test("a square says what is on it", () => {
  assert.equal(squareLabel(match(), 2), "C1, red T junction, open east, south, west, locked by Red Architect, Red Architect is here");
  assert.equal(squareLabel(match(), 0), "A1, Power Well, empty");
});

test("heading and end screen", () => {
  assert.deepEqual(turnHeading(match()), { text: "Red Architect's Turn", className: "red-turn" });
  const lost = match({ over: true, winner: 2, resultText: "Edge link established." });
  assert.equal(turnHeading(lost).text, "Blue Architect wins");
  assert.equal(endgame(lost).headline, "DEFEAT");
  assert.equal(endgame(match({ over: true, winner: 1 })).headline, "VICTORY");
  assert.equal(endgame(match({ over: true, winner: 2, hasPerson: false })).headline, "VICTORY");
  assert.equal(endgame(match({ over: true, winner: 3 })).headline, "DRAW");
});

test("the log is newest first and bounded", () => {
  assert.deepEqual(newestFirst(["b", "a"], ["c", "d"], 3), ["d", "c", "b"]);
});
