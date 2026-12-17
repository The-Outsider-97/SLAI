import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { KIND_REACH, KIND_SYMBOL, KIND_VALUE, SCORE_VALUE, formationProblem, ownPieceNumber, pieceId, pieceIndex, reachOf, replay, repositionDeployment, scoreText, tileName } from "../src/client/logic.js";
import type { PlanMove, TurnRecord } from "../src/client/types.js";

const at = (size: number, row: number, col: number): number => row * size + col;
const reach = (size: number, row: number, col: number) => reachOf(size, "cavalry", at(size, row, col));

describe("Cavalry reach", () => {
  it("has 20 destinations in the interior: 1-3 straight and 1-2 diagonal in every direction", () => {
    for (const size of [13, 15]) {
      const r = reach(size, 6, 6);
      assert.equal(r.length, 20);
      assert.equal(new Set(r.map((x) => x.to)).size, 20);
    }
  });
  it("every destination lists exactly the tiles on the way, in order", () => {
    for (const x of reach(15, 7, 7)) {
      const from = at(15, 7, 7);
      const dr = Math.sign(Math.floor(x.to / 15) - 7);
      const dc = Math.sign((x.to % 15) - 7);
      const steps = Math.max(Math.abs(Math.floor(x.to / 15) - 7), Math.abs((x.to % 15) - 7));
      assert.equal(x.crossed.length, steps - 1);
      x.crossed.forEach((t, i) => assert.equal(t, from + (dr * 15 + dc) * (i + 1)));
    }
  });
  it("is cut by the edge of the board, never wrapped", () => {
    assert.equal(reach(13, 0, 0).length, 3 + 3 + 2);          // right 3, down 3, one diagonal pair of 2
    const corner = reach(13, 0, 0).map((r) => tileName(13, r.to)).sort();
    assert.deepEqual(corner, ["A2", "A3", "A4", "B1", "B2", "C1", "C3", "D1"].sort());
  });
  it("is longer than every other kind and says so", () => {
    for (const kind of ["scout", "warden", "strategos"] as const) assert.ok(reachOf(13, kind, at(13, 6, 6)).length < 20);
    assert.ok(/never across an enemy/.test(KIND_REACH.cavalry));
  });
});

describe("Cavalry value", () => {
  it("is 2 as material and 0 on the core", () => {
    assert.equal(KIND_VALUE.cavalry, 2);
    assert.equal(SCORE_VALUE.cavalry, 0);
    assert.equal(KIND_SYMBOL.cavalry, "K");
    assert.notEqual(KIND_SYMBOL.cavalry, KIND_SYMBOL.strategos);
    assert.ok(/0 core points and no centre multiplier/.test(scoreText("cavalry")));
    assert.ok(/scores 6 \(12 on the centre\)|scores 3 \(6 on the centre\)/.test(scoreText("strategos")));
  });
});

describe("pieces of a thirty-piece side", () => {
  it("number A1..A30 and B1..B30 and round-trip through the position list", () => {
    for (let i = 0; i < 60; i++) assert.equal(pieceIndex(pieceId(i, 30), 30), i);
    assert.equal(pieceId(0, 30), "A1");
    assert.equal(pieceId(29, 30), "A30");
    assert.equal(pieceId(30, 30), "B1");
    assert.equal(pieceId(59, 30), "B30");
    assert.equal(pieceIndex("B10", 30), 39);
    assert.equal(pieceIndex("A10", 30), 9);
  });
  it("accepts canonical identifiers only", () => {
    assert.equal(ownPieceNumber("A30", 0, 30), 30);
    assert.equal(ownPieceNumber("B1", 1, 30), 1);
    for (const bad of ["A0", "A31", "A01", "A-1", "A1.5", "a1", "B1", "A", "", "A100"]) assert.equal(ownPieceNumber(bad, 0, 30), null, bad);
    assert.equal(ownPieceNumber("A10", 0, 9), null);
    assert.equal(ownPieceNumber("A9", 0, 9), 9);
  });
  it("replays a turn on a fifteen by fifteen board", () => {
    const before = Array.from({ length: 60 }, (_, i) => i);
    const record = { turn: 1, suddenDeath: false, before, plans: [[], []], choices: null, outcome: null, after: before, points: [0, 0],
      slots: [{ slot: 1, moves: [{ side: 1, piece: "B30", from: 59, to: 200, outcome: "moved", eliminated: [] }], eliminated: ["A30"], points: [0, 0] }] } as unknown as TurnRecord;
    const frames = replay(record);
    assert.equal(frames[1]?.[59], 200);
    assert.equal(frames[1]?.[29], -1);
    assert.equal(frames[1]?.[28], 28);
  });
});

describe("deploying a larger army", () => {
  const size = 15;
  const zone = [...Array(15).keys(), ...Array.from({ length: 15 }, (_, c) => at(size, 1, c))];
  const own = (side: "A" | "B"): PlanMove[] => zone.map((t, i) => ({ piece: `${side}${i + 1}`, to: [Math.floor(t / size), t % size] }));
  it("needs every one of the thirty pieces once", () => {
    assert.equal(formationProblem(own("A"), zone, size, 0), null);
    assert.ok(/30 pieces/.test(formationProblem(own("A").slice(1), zone, size, 0) ?? ""));
    assert.ok(/own 30 pieces/.test(formationProblem(own("B"), zone, size, 0) ?? ""));
    const dup = own("A"); dup[3] = { ...dup[3]!, piece: "A2" };
    assert.ok(/30 pieces/.test(formationProblem(dup, zone, size, 0) ?? ""));
  });
  it("rejects a tile outside the home ranks and swaps inside them", () => {
    const pieces = own("A");
    assert.throws(() => repositionDeployment(pieces, "A1", at(size, 2, 0), zone, size, 0), /home ranks/);
    const swapped = repositionDeployment(pieces, "A1", zone[29]!, zone, size, 0);
    assert.equal(formationProblem(swapped, zone, size, 0), null);
    assert.deepEqual(swapped.find((p) => p.piece === "A30")?.to, pieces[0]?.to);
  });
});
