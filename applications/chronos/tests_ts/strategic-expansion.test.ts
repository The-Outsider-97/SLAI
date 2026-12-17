import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { PlanDraft, applySlot, describeMove, formationProblem, planProblem, repositionDeployment, slotCount } from "../src/client/logic.js";
import type { PlanMove, Side } from "../src/client/types.js";

describe("variable movement slots and tactical delays", () => {
  for (const limit of [3, 4, 5, 6]) it(`edits a ${limit}-slot plan without counting a delay as a movement`, () => {
    const draft = new PlanDraft(9, limit, 1);
    for (let i = 0; i < limit - 1; i++) assert.equal(draft.set(`A${i+1}`, 9+i), true);
    assert.equal(draft.insertDelay(0), true);
    assert.equal(draft.length, limit);
    assert.equal(draft.movementCount, limit-1);
    assert.equal(draft.set("A9", 17), false);
    assert.equal(draft.insertDelay(1), false);
    const required = { min: 1, max: limit, slots: limit, maxDelays: 1 };
    assert.equal(planProblem(draft.moves, required), null);
    draft.shift("delay", 1);
    assert.equal(draft.moves[1]?.action, "delay");
    draft.remove("delay");
    assert.equal(draft.movementCount, limit-1);
    assert.equal(slotCount({ movesPerTurn: limit }), limit);
  });
  it("rejects mandatory-movement bypass, disabled delays, trailing delays and duplicate pieces", () => {
    const move: PlanMove = { piece: "A1", to: [1, 0] };
    const delay: PlanMove = { action: "delay", piece: "delay", to: [-1, -1] };
    const required = { min: 2, max: 2, slots: 3, maxDelays: 1 };
    assert.ok(/every piece/.test(planProblem([delay, move], required)!));
    assert.ok(/precede/.test(planProblem([move, delay], required)!));
    assert.ok(/disabled/.test(planProblem([delay, move], { min: 1, max: 5 })!));
    assert.ok(/twice/.test(planProblem([move, move], required)!));
    assert.equal(new PlanDraft(9, 5).insertDelay(), false);
  });
  it("refuses incompatible loaded advice without clipping or changing the draft", () => {
    const draft = new PlanDraft(9, 3);
    draft.set("A1", 9);
    const before = structuredClone(draft.moves);
    assert.equal(draft.load(Array.from({ length: 4 }, (_, i) => ({ piece: `A${i+1}`, to: [1, i] }))), false);
    assert.deepEqual(draft.moves, before);
    assert.equal(draft.load([{ action: "delay", piece: "delay", to: [-1, -1] }]), false);
  });
  it("replays a delay while the opponent's corresponding move still executes", () => {
    const before = Array.from({ length: 18 }, (_, i) => i);
    const after = applySlot(before, { slot: 1, points: [0, 0], eliminated: [], moves: [
      { side: 0, piece: "delay", to: -1, from: null, outcome: "delay", eliminated: [] },
      { side: 1, piece: "B1", to: 63, from: 9, outcome: "moved", eliminated: [] },
    ] });
    assert.equal(after[0], before[0]);
    assert.equal(after[9], 63);
    assert.equal(describeMove(9, { side: 0, piece: "delay", to: -1, outcome: "delay" }), "Player 1 delays for this slot");
  });
});

describe("custom deployment editing", () => {
  for (const size of [9, 11, 13]) for (const side of [0, 1] as Side[]) it(`swaps and validates pieces on side ${side}, board ${size}`, () => {
    const offset = (size-9)/2;
    const row = side === 0 ? 0 : size-1;
    const zone = Array.from({ length: 9 }, (_, i) => row*size+offset+i);
    const pieces: PlanMove[] = zone.map((tile, i) => ({ piece: `${side === 0 ? "A" : "B"}${i+1}`, to: [row, tile % size] }));
    const original = structuredClone(pieces);
    assert.equal(formationProblem(pieces, zone, size, side), null);
    const swapped = repositionDeployment(pieces, pieces[0]!.piece, zone[4]!, zone, size, side);
    assert.deepEqual(pieces, original);
    assert.deepEqual(swapped[0]?.to, original[4]?.to);
    assert.deepEqual(swapped[4]?.to, original[0]?.to);
    assert.equal(formationProblem(swapped, zone, size, side), null);
    assert.throws(() => repositionDeployment(swapped, pieces[0]!.piece, size*size, zone, size, side), /home rank/);
    assert.throws(() => repositionDeployment(swapped, "dragon", zone[2]!, zone, size, side), /nine pieces/);
    const overlap = structuredClone(pieces);
    overlap[1]!.to = overlap[0]!.to;
    assert.ok(/distinct/.test(formationProblem(overlap, zone, size, side)!));
    assert.ok(/nine pieces/.test(formationProblem(pieces.slice(1), zone, size, side)!));
  });
});
