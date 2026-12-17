import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { armyKindOf, formationProblem, rematchOf } from "../src/client/logic.js";
import type { Kind, MatchView, PlanMove } from "../src/client/types.js";

const finished = (mode: MatchView["mode"], viewer: 0 | 1 | null, seats: MatchView["seats"]): Pick<MatchView, "mode" | "seats" | "viewer" | "rules"> => ({
  mode, viewer, seats, rules: { size: 11, movesPerTurn: 4, winPoints: 5, maxTurns: 40, tacticalDelays: true, maxDelays: 1 },
});
const prefs = { side: 0, npc_level: "veteran" };

describe("play again", () => {
  it("repeats the finished game's setup", () => {
    const r = rematchOf(finished("player-npc", 1, [{ kind: "npc", level: "rookie" }, { kind: "player" }]), prefs, false);
    assert.deepEqual(r, { mode: "player-npc", side: 1, npcLevel: "rookie", size: 11, movesPerTurn: 4, tacticalDelays: true, cavalry: false });
  });
  it("swaps the human seat on request", () => {
    const m = finished("player-slai", 0, [{ kind: "player" }, { kind: "slai" }]);
    assert.equal(rematchOf(m, prefs, true).side, 1);
    assert.equal(rematchOf({ ...m, viewer: 1 }, prefs, true).side, 0);
  });
  it("follows the SLAI seat when SLAI watches a scripted opponent", () => {
    const m = finished("npc-slai", null, [{ kind: "npc", level: "regular" }, { kind: "slai" }]);
    assert.equal(rematchOf(m, prefs, false).side, 1);
    assert.equal(rematchOf(m, prefs, true).side, 0);
    assert.equal(rematchOf(m, prefs, false).npcLevel, "regular");
  });
  it("has no seat to swap between two SLAI players", () => {
    const m = finished("slai-slai", null, [{ kind: "slai" }, { kind: "slai" }]);
    assert.equal(rematchOf(m, { side: 1, npc_level: "veteran" }, true).side, 1);
    assert.equal(rematchOf(m, { side: 1, npc_level: "veteran" }, false).side, 1);
  });
  it("falls back to the saved preference when the seat or level cannot be read", () => {
    const m = finished("player-slai", null, [{ kind: "player" }, { kind: "slai" }]);
    assert.equal(rematchOf(m, { side: 1, npc_level: "regular" }, false).side, 1);
    assert.equal(rematchOf(m, { side: 1, npc_level: "regular" }, false).npcLevel, "regular");
  });
});

describe("armies", () => {
  it("a rematch keeps the Cavalry option of the finished game", () => {
    const base = finished("player-npc", 0, [{ kind: "player" }, { kind: "npc", level: "rookie" }]);
    const r = rematchOf({ ...base, rules: { size: 15, movesPerTurn: 5, winPoints: 5, maxTurns: 40, cavalry: true } }, prefs, false);
    assert.equal(r.cavalry, true);
    assert.equal(r.size, 15);
  });
  const kinds: Kind[] = ["scout", "scout", "warden", "warden", "strategos", "warden", "warden", "warden", "warden"];
  it("reads a piece's kind from its number, for either side", () => {
    assert.equal(armyKindOf(kinds, "A5"), "strategos");
    assert.equal(armyKindOf(kinds, "B1"), "scout");
    assert.equal(armyKindOf(kinds, "B9"), "warden");
  });
  it("accepts any arrangement of the nine pieces whatever the army", () => {
    const zone = Array.from({ length: 9 }, (_, i) => 9 * 8 + i);
    const pieces: PlanMove[] = Array.from({ length: 9 }, (_, i) => ({ piece: `B${i + 1}`, to: [8, i] }));
    assert.equal(formationProblem(pieces, zone, 9, 1), null);
    assert.ok(/nine pieces/.test(formationProblem(pieces.slice(1), zone, 9, 1) ?? ""));
    assert.ok(/own nine pieces/.test(formationProblem(pieces.map((p) => ({ ...p, piece: p.piece.replace("B", "A") })), zone, 9, 1) ?? ""));
  });
});
