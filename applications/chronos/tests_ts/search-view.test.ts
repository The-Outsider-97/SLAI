import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { planRows, searchRows } from "../src/client/search-view.js";
import { DEFAULT_SLOTS, MAX_SLOTS, reasonText, slotCount } from "../src/client/logic.js";
import type { Explanation } from "../src/client/types.js";

type Search = NonNullable<Explanation["search"]>;
type Plan = NonNullable<Explanation["plan"]>;
const base: Search = { samples: 12, simulations: 480, candidates: 40, securityLevel: 0.31, lambda: 0.4, probability: 0.2, overridden: false, truncated: false };
const labels = (rows: Array<[string, string]>): string[] => rows.map((r) => r[0]);

describe("search wording (F18)", () => {
  it("older records without the new fields still render, with no zeros invented", () => {
    const rows = searchRows(base);
    assert.ok(!labels(rows).includes("Upper bound of this sample"));
    assert.ok(!labels(rows).includes("Worst case of the final draw"));
    assert.ok(/12 sampled opponent plans/.test(rows[0]![1]));
    assert.ok(/Safe value in this sample/.test(rows[1]![0]));
    assert.ok(/only/.test(rows[1]![1]));
  });
  it("states the coverage, the bound and the gap when the backend supplies them", () => {
    const rows = searchRows({ ...base, columns: 12, stratifiedColumns: 4, securityUpperBound: 0.36, primalDualGap: 0.05, finalWorstCase: 0.28 });
    assert.ok(/4 one per style, the rest sampled/.test(rows[0]![1]));
    const bound = rows.find((r) => r[0] === "Upper bound of this sample")!;
    assert.ok(/0\.36/.test(bound[1]));
    assert.ok(/within 0\.050/.test(bound[1]));
    assert.ok(/0\.28/.test(rows.find((r) => r[0] === "Worst case of the final draw")![1]));
  });
  it("says so when the opponent's plans were enumerated and when time ran out", () => {
    const rows = searchRows({ ...base, exhaustiveOpponent: true, truncated: true });
    assert.ok(/every legal opponent plan/.test(rows[0]![1]));
    assert.ok(/time-boxed/.test(rows[0]![1]));
  });
  it("reports a degenerate final draw", () => {
    assert.ok(labels(searchRows({ ...base, degenerate: true })).includes("Note"));
  });
  it("non-finite numbers are shown as a dash, never as NaN", () => {
    const rows = searchRows({ ...base, securityLevel: Number.NaN, securityUpperBound: Number.POSITIVE_INFINITY, finalWorstCase: null });
    for (const [, v] of rows) assert.ok(!/NaN|Infinity/.test(v), v);
  });
  it("win and lose are described as shares of the sampled plans", () => {
    const plan: Plan = { value: 0.2, worstQuarter: 0.1, strategosRisk: 0.05, winChance: 0.25, loseChance: 0.5, moves: 4, sampledColumns: 12, worstColumn: -0.4 };
    const rows = planRows(plan);
    assert.ok(!labels(rows).some((l) => /chance/i.test(l)), "no 'chance' wording");
    assert.ok(/25% \/ 50% of the 12 sampled plans/.test(rows.find((r) => r[0] === "Sampled wins / losses")![1]));
    assert.ok(labels(rows).includes("Worst single opponent plan"));
    const old = planRows({ ...plan, sampledColumns: undefined, worstColumn: undefined });
    assert.ok(/of the sampled plans/.test(old.find((r) => r[0] === "Sampled wins / losses")![1]));
    assert.ok(!labels(old).includes("Worst single opponent plan"));
  });
});

describe("rules-driven wording and slots (F17)", () => {
  it("one slot per move the rules allow, within the game's limits", () => {
    for (const n of [1, 3, 5, 7, 9]) assert.equal(slotCount({ movesPerTurn: n }), n);
    assert.equal(slotCount(null), DEFAULT_SLOTS);
    assert.equal(slotCount(undefined), DEFAULT_SLOTS);
  });
  it("unusable values fall back to the default instead of rendering nonsense", () => {
    for (const bad of [0, -1, 10, 2.5, Number.NaN, "5", null, undefined]) assert.equal(slotCount({ movesPerTurn: bad }), DEFAULT_SLOTS, String(bad));
    assert.equal(MAX_SLOTS, 9);
  });
  it("result reasons name the active core-point target", () => {
    assert.equal(reasonText("core", 5), "held the core with 5 or more points");
    assert.equal(reasonText("core", 8), "held the core with 8 or more points");
    assert.equal(reasonText("tiebreak_centre", 3), "both reached 3 points: the centre decided");
    assert.equal(reasonText("tiebreak_fewest", 12), "both reached 12 points: fewer pieces used decided");
  });
  it("without a known target the wording stays generic rather than naming a wrong number", () => {
    assert.equal(reasonText("core"), "held the core with at least the target number of points");
    assert.equal(reasonText("tiebreak_centre", null), "both reached the target: the centre decided");
    assert.equal(reasonText("tiebreak_fewest", 0), "both reached the target: fewer pieces used decided");
  });
  it("reasons that never named a number are unchanged, and unknown ones are readable", () => {
    assert.equal(reasonText("strategos", 8), "the Strategos was eliminated");
    assert.equal(reasonText("some_new_reason"), "some new reason");
  });
});
