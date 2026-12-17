import { readFileSync } from "node:fs";
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { PlanDraft, applySlot, coreModifier, describeMove, pieceId, pieceIndex, planProblem, reachOf, replay, tileName, tileOf, viewFlip } from "../src/client/logic.js";
import type { TurnRecord } from "../src/client/types.js";

const names = (size: number, kind: "scout" | "warden" | "strategos" | "cavalry", row: number, col: number): string[] => reachOf(size, kind, row * size + col).map((r) => tileName(size, r.to)).sort();

describe("reach", () => {
  it("a Strategos moves 1 adjacent tile; Scouts and Wardens keep their geometry", () => {
    assert.deepEqual(names(9, "scout", 4, 4), ["C5", "D4", "D5", "D6", "E3", "E4", "E6", "E7", "F4", "F5", "F6", "G5"].sort());
    assert.deepEqual(names(9, "warden", 2, 2), ["B3", "C2", "C4", "D3"]);
    assert.deepEqual(names(9, "strategos", 4, 4), ["D4", "D5", "D6", "E4", "E6", "F4", "F5", "F6"]);
  });
  it("respects the edges", () => {
    assert.deepEqual(names(9, "scout", 0, 0), ["A2", "A3", "B1", "B2", "C1"]);
  });
  it("matches the authoritative Python geometry for every tile and piece on every board", () => {
    const data = JSON.parse(readFileSync(new URL("./fixtures/reach.json", import.meta.url), "utf8")) as Array<[number, number, number, Array<[number, number[]]>]>;
    const kinds = ["scout", "warden", "strategos", "cavalry"] as const;
    for (const [size, kind, from, expected] of data) {
      const actual = reachOf(size, kinds[kind]!, from).map((r): [number, number[]] => [r.to, r.crossed]).sort((a, b) => a[0] - b[0]);
      assert.deepEqual(actual, expected, `${size}: ${kind} from ${from}`);
    }
  });
  it("a two-tile move crosses the tile between", () => {
    const two = reachOf(9, "scout", 4 * 9 + 4).filter((r) => r.crossed.length > 0);
    assert.equal(two.length, 4);
    for (const r of two) assert.equal(Math.abs(tileOf(9, r.to).row - 4) + Math.abs(tileOf(9, r.to).col - 4), 2);
  });
});

describe("the core", () => {
  it("is the 3x3 middle, doubled at the centre, on every board size", () => {
    for (const size of [9, 11, 13, 15]) {
      const mid = Math.floor(size / 2);
      assert.equal(coreModifier(size, mid * size + mid), 2);
      assert.equal(coreModifier(size, (mid - 1) * size + mid + 1), 1);
      assert.equal(coreModifier(size, (mid - 2) * size + mid), 0);
    }
  });
});

describe("plan editing", () => {
  it("takes slots in order, lets a piece change its move, and stops at the maximum", () => {
    const d = new PlanDraft(9, 3);
    assert.ok(d.set("A1", 9) && d.set("A2", 10) && d.set("A3", 11));
    assert.equal(d.set("A4", 12), false);
    assert.ok(d.set("A2", 19));
    assert.deepEqual(d.moves.map((m) => m.piece), ["A1", "A2", "A3"]);
    assert.deepEqual(d.moves[1]?.to, [2, 1]);
  });
  it("removes, shifts and reports what is missing", () => {
    const d = new PlanDraft(9, 5);
    d.set("A1", 9); d.set("A2", 10); d.set("A3", 11);
    d.shift("A3", -1);
    assert.deepEqual(d.moves.map((m) => m.piece), ["A1", "A3", "A2"]);
    d.remove("A1");
    assert.equal(d.length, 2);
    assert.equal(planProblem([], { min: 1, max: 5 }), "Plan at least one move.");
    assert.ok(/every piece must move/.test(planProblem(d.moves, { min: 4, max: 4 }) ?? ""));
    assert.equal(planProblem(d.moves, { min: 1, max: 5 }), null);
  });
});

describe("piece ids", () => {
  it("round-trips", () => {
    for (let i = 0; i < 18; i++) assert.equal(pieceIndex(pieceId(i)), i);
    assert.equal(pieceIndex("B5"), 13);
  });
});

describe("replaying a turn", () => {
  it("lands moves and removes the fallen, slot by slot, ending where the server says", () => {
    const record = {
      turn: 1, suddenDeath: false, before: [...Array(18).keys()].map((i) => (i < 9 ? i : 72 + (i - 9))), plans: [[], []], choices: null, outcome: null, points: [0, 0],
      slots: [
        { slot: 0, moves: [{ side: 0, piece: "A1", from: 0, to: 18, outcome: "moved", eliminated: [] }, { side: 1, piece: "B1", from: 72, to: 54, outcome: "moved", eliminated: [] }], eliminated: [], points: [0, 0] },
        { slot: 1, moves: [{ side: 0, piece: "A1", from: 18, to: 36, outcome: "clash", eliminated: ["A1", "B1"] }], eliminated: ["A1", "B1"], points: [0, 0] },
      ],
      after: [] as number[],
    } as unknown as TurnRecord;
    const frames = replay(record);
    assert.equal(frames.length, 3);
    assert.equal(frames[1]?.[0], 18);
    assert.equal(frames[1]?.[9], 54);
    assert.equal(frames[2]?.[0], -1);
    assert.equal(frames[2]?.[9], -1);
    assert.equal(applySlot(record.before, record.slots[0]!)[0], 18);
  });
  it("describes moves in words", () => {
    assert.equal(describeMove(9, { side: 0, piece: "A5", to: 40, outcome: "moved" }), "Player 1 A5 moves to E5");
  });
});

describe("turns recorded by the real rules engine", () => {
  const games = JSON.parse(readFileSync(new URL("./fixtures/games-v2.json", import.meta.url), "utf8")) as Array<{ size: number; history: TurnRecord[] }>;
  it("replay to exactly the positions the engine reports", () => {
    let turns = 0;
    for (const g of games) for (const rec of g.history) {
      const frames = replay(rec);
      assert.equal(frames.length, rec.slots.length + 1);
      if (rec.note !== "resigned") assert.deepEqual(frames[frames.length - 1], rec.after, `turn ${rec.turn}`);
      turns += 1;
    }
    assert.ok(turns >= 20);
  });
  it("every move names a legal destination for its piece (what the board offers is what the engine accepts)", () => {
    const kinds = (id: string): "scout" | "warden" | "strategos" => { const n = Number(id.slice(1)); return n === 5 ? "strategos" : n === 4 || n === 6 ? "warden" : "scout"; };
    for (const g of games) for (const rec of g.history) for (const slot of rec.slots) for (const m of slot.moves) {
      if (m.from === null) continue;
      assert.ok(reachOf(g.size, kinds(m.piece), m.from).some((r) => r.to === m.to), `${m.piece} ${m.from}->${m.to}`);
    }
  });
  it("legacy records still replay without applying current movement rules to past moves", () => {
    const legacy = JSON.parse(readFileSync(new URL("./fixtures/games.json", import.meta.url), "utf8")) as Array<{ history: TurnRecord[] }>;
    for (const game of legacy) for (const record of game.history) {
      const frames = replay(record);
      if (record.note !== "resigned") assert.deepEqual(frames[frames.length - 1], record.after);
    }
  });
});

describe("the board turned for the person", () => {
  it("seats the person at the near edge: Player 1 (home row 0) turns the board, Player 2 does not, a watcher sees it unturned", () => {
    assert.equal(viewFlip(0), true);
    assert.equal(viewFlip(1), false);
    assert.equal(viewFlip(null), false);
  });
});
