import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { WorldModel } from "../src/client/model.js";
import type { Feature, HistoryStep, ProposalView, Stats, WorldSummary } from "../src/client/types.js";

const feature = (id: number, type: Feature["type"], name: string, extra: Partial<Feature> = {}): Feature => ({ id, key: `k${id}`, type, name, description: "", visible: true, labels: true, deleted: false, status: "authored", parents: [], ...extra });
const summary = (revision: number): WorldSummary => ({ dataset: "t", width: 4, height: 2, revision, next: 10, cursor: revision, historyLength: revision, canUndo: revision > 0, canRedo: false, undoLabel: null, redoLabel: null });
const stat = (cells: number, lon = 0): Stats => ({ cells, area: cells / 8, centroid: [lon, 0] });

function model(): WorldModel {
  const m = new WorldModel();
  m.w = 4; m.h = 2;
  m.owners = Uint32Array.from([1, 2, 2, 3, 1, 2, 3, 3]);
  m.landmass = Uint32Array.from([0, 5, 5, 6, 0, 5, 6, 6]);
  m.features = new Map([[1, feature(1, "ocean", "")], [2, feature(2, "country", "Alpha")], [3, feature(3, "country", "")],
    [8, feature(8, "river", "Nile", { geometry: { type: "LineString", coordinates: [[0, 0], [10, 10]] } })]]);
  m.stats = new Map([[1, stat(2)], [2, stat(3)], [3, stat(3, 90)]]);
  m.landmasses = [{ id: 5, type: "island", name: "Isle", anchor: null, cells: 3, parent: null }, { id: 6, type: "continent", name: "", anchor: null, cells: 3, parent: null }];
  m.summary = summary(0);
  return m;
}

const proposal = (over: Partial<ProposalView>): ProposalView => ({ token: "t", label: "x", baseRevision: 0, created: [], warnings: [], patch: [], cellsChanged: 0, features: [], info: {}, reload: false, names: {}, ...over });

describe("world model", () => {
  it("names things, falling back to a readable placeholder", () => {
    const m = model();
    assert.equal(m.name(2), "Alpha");
    assert.equal(m.name(3), "Territory 3");
    assert.equal(m.name(1), "Ocean 1");
    assert.equal(m.name(99), "#99");
    assert.equal(m.landmassName(6), "Landmass 6");
  });

  it("lists territories named first, then by size, and only those that still own cells", () => {
    const m = model();
    assert.deepEqual(m.territories("country").map((f) => f.id), [2, 3]);
    m.stats.delete(3);
    assert.deepEqual(m.territories("country").map((f) => f.id), [2]);
  });

  it("reads who owns a place and what stands on a landmass", () => {
    const m = model();
    assert.equal(m.ownerAt(-170, 45), 1);
    assert.equal(m.landmassAt(-80, 45), 5);
    assert.deepEqual(m.ownersOfLandmass(5), [{ id: 2, cells: 3 }]);
    assert.deepEqual(m.ownersOfLandmass(6).map((o) => o.id), [3]);
  });

  it("follows a committed change: patch, records, statistics and the summary", async () => {
    const m = model();
    const v0 = m.version;
    await m.applyCommitted(proposal({ patch: [[1, 2, 2, 3]], features: [feature(3, "country", "Beta")], stats: { "2": stat(1), "3": stat(5) }, gone: [], world: summary(1) }));
    assert.deepEqual([...m.owners].slice(0, 4), [1, 3, 3, 3]);
    assert.equal(m.name(3), "Beta");
    assert.equal(m.stats.get(3)?.cells, 5);
    assert.equal(m.summary.revision, 1);
    assert.ok(m.version > v0);
  });

  it("drops a territory that no longer owns anything", async () => {
    const m = model();
    await m.applyCommitted(proposal({ patch: [[1, 2, 2, 3], [5, 1, 2, 3]], stats: { "3": stat(6) }, gone: [2], world: summary(1) }));
    assert.equal(m.stats.has(2), false);
    assert.equal(m.isActive(2), false);
    assert.equal(m.isActive(3), true);
  });

  it("undo and redo are exact opposites", () => {
    const m = model();
    const before = m.owners.slice();
    const step = (direction: -1 | 1): HistoryStep => ({ direction, label: "x", patch: [[1, 2, 2, 3]], records: { "3": feature(3, "country", "Beta") }, world: summary(1), stats: { "3": stat(5) }, gone: [] });
    m.applyHistory(step(1));
    assert.deepEqual([...m.owners].slice(1, 3), [3, 3]);
    m.applyHistory(step(-1));
    assert.deepEqual([...m.owners], [...before]);
  });

  it("undoing a creation removes the record", () => {
    const m = model();
    m.features.set(9, feature(9, "country", "New"));
    m.applyHistory({ direction: -1, label: "x", patch: [], records: { "9": null }, world: summary(0), stats: {}, gone: [9] });
    assert.equal(m.feature(9), undefined);
  });

  it("vector features count as active and are found by type", () => {
    const m = model();
    assert.equal(m.isActive(8), true);
    assert.deepEqual(m.vectors("river").map((f) => f.id), [8]);
    assert.deepEqual(m.vectors("lake"), []);
    assert.deepEqual(m.centroid(8), [5, 5]);
  });
});

describe("start-up reporting", () => {
  it("reports each piece of the world as it arrives", async () => {
    const { api } = await import("../src/client/api.js");
    const saved = { world: api.world, owners: api.owners, landmassRaster: api.landmassRaster, landmasses: api.landmasses };
    const rle = new Uint8Array(0);
    Object.assign(api, {
      world: async () => ({ ...summary(0), width: 0, height: 0, features: [], stats: {} }),
      owners: async () => rle, landmassRaster: async () => rle, landmasses: async () => [],
    });
    try {
      const seen: Array<[number, number]> = [];
      await WorldModel.load((done, total) => seen.push([done, total])).catch(() => undefined);   // the empty pictures cannot be decoded; the steps were still reported
      assert.deepEqual(seen, [[1, 4], [2, 4], [3, 4], [4, 4]]);
    } finally { Object.assign(api, saved); }
  });
});
