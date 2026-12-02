import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { Editor, type EditorApi } from "../src/client/editor.js";
import { WorldModel } from "../src/client/model.js";
import type { Feature, HistoryStep, ProposalView, SelectReply, Stats, WorldSummary } from "../src/client/types.js";

/** A 8×2 world: ocean (1) on the left four columns, then three countries (2, 3, 4) of two columns each. Landmass 7 = columns 4-5, landmass 8 = columns 6-7 on row 0. */
const W = 8, H = 2;
const feature = (id: number, type: "country" | "ocean", name: string): Feature => ({ id, key: `k${id}`, type, name, description: "", visible: true, labels: true, deleted: false, status: "authored", parents: [] });
const summary = (revision: number): WorldSummary => ({ dataset: "t", width: W, height: H, revision, next: 9, cursor: revision, historyLength: revision, canUndo: true, canRedo: false, undoLabel: "x", redoLabel: null });

function model(): WorldModel {
  const m = new WorldModel();
  m.w = W; m.h = H;
  m.owners = Uint32Array.from([1, 1, 1, 1, 2, 2, 3, 3, 1, 1, 1, 1, 2, 2, 4, 4]);
  m.landmass = Uint32Array.from([0, 0, 0, 0, 7, 7, 8, 8, 0, 0, 0, 0, 7, 7, 8, 8]);
  m.features = new Map([[1, feature(1, "ocean", "Sea")], [2, feature(2, "country", "Alpha")], [3, feature(3, "country", "Beta")], [4, feature(4, "country", "Gamma")]]);
  const stat = (cells: number): Stats => ({ cells, area: cells, centroid: [0, 0] });
  m.stats = new Map([[1, stat(8)], [2, stat(4)], [3, stat(2)], [4, stat(2)]]);
  m.landmasses = [{ id: 7, type: "island", name: "Isle", anchor: null, cells: 4, parent: null }, { id: 8, type: "island", name: "Rock", anchor: null, cells: 4, parent: null }];
  m.summary = summary(0);
  return m;
}

const view = (over: Partial<ProposalView> = {}): ProposalView => ({
  token: "tok", label: "Unite", baseRevision: 0, created: [], warnings: [], patch: [], cellsChanged: 0, features: [], info: {}, reload: false, names: {}, ...over,
});

interface Deferred<T> { promise: Promise<T>; resolve(v: T): void; reject(e: unknown): void }
function deferred<T>(): Deferred<T> { let resolve!: (v: T) => void, reject!: (e: unknown) => void; const promise = new Promise<T>((a, b) => { resolve = a; reject = b; }); return { promise, resolve, reject }; }

function fake(over: Partial<EditorApi> = {}): { api: EditorApi; calls: Array<[string, unknown]> } {
  const calls: Array<[string, unknown]> = [];
  const api: EditorApi = {
    select: async (points) => { calls.push(["select", points]); return { cells: 0, territories: [], landmasses: [] } as SelectReply; },
    preview: async (op, body) => { calls.push([`preview:${op}`, body]); return view(); },
    apply: async (op, body) => { calls.push([`apply:${op}`, body]); return view({ committed: true }); },
    commit: async (token) => { calls.push(["commit", token]); return view({ committed: true, world: summary(1), stats: {}, gone: [] }); },
    undo: async () => { calls.push(["undo", null]); throw new Error("not used"); },
    redo: async () => { calls.push(["redo", null]); throw new Error("not used"); },
    ...over,
  };
  return { api, calls };
}

const editor = (api: EditorApi, m = model()): Editor => new Editor(m, api, () => 1);

describe("editor: entering and leaving", () => {
  it("enters and leaves explicitly", () => {
    const e = editor(fake().api);
    assert.equal(e.active, false);
    e.enter();
    assert.equal(e.active, true);
    e.exit();
    assert.equal(e.active, false);
  });

  it("leaves even in the middle of a drawing, with a preview waiting", async () => {
    const e = editor(fake().api);
    e.enter();
    e.setTool("split");
    e.draft = [[0, 0], [10, 10]];
    await e.unite("X", null);
    assert.ok(e.pending);
    assert.equal(e.unsaved(), true);
    e.exit();
    assert.equal(e.active, false);
    assert.equal(e.pending, null);
    assert.deepEqual(e.draft, []);
    assert.equal(e.unsaved(), false);
  });

  it("leaves while a request is still in flight, and the late answer changes nothing", async () => {
    const slow = deferred<ProposalView>();
    const { api } = fake({ preview: () => slow.promise });
    const e = editor(api);
    e.enter();
    e.selected.add(2); e.selected.add(3);
    const running = e.unite("Union", null);
    assert.equal(e.busy, true);
    e.exit();
    assert.equal(e.busy, false, "busy never traps the user in Edit");
    slow.resolve(view({ label: "late" }));
    await running;
    assert.equal(e.pending, null);
    assert.equal(e.active, false);
  });

  it("re-enters cleanly after leaving", () => {
    const e = editor(fake().api);
    e.enter(); e.selected.add(2); e.exit(); e.enter();
    assert.equal(e.selected.size, 0);
    assert.equal(e.tool, "pick");
  });

  it("Escape backs out one level at a time and finally leaves", async () => {
    const e = editor(fake().api);
    e.enter();
    e.setTool("split");
    e.selected.add(2);
    e.draft = [[1, 1], [2, 2]];
    assert.equal(e.back(), false);            // drawing dropped
    assert.deepEqual(e.draft, []);
    assert.equal(e.tool, "split");
    assert.equal(e.back(), false);            // tool reset
    assert.equal(e.tool, "pick");
    assert.equal(e.back(), false);            // selection cleared
    assert.equal(e.selected.size, 0);
    assert.equal(e.back(), true);             // Edit left
    assert.equal(e.active, false);
  });

  it("Escape closes a pending preview before anything else", async () => {
    const e = editor(fake().api);
    e.enter(); e.selected.add(2); e.selected.add(3);
    await e.unite("U", null);
    assert.ok(e.pending);
    assert.equal(e.back(), false);
    assert.equal(e.pending, null);
    assert.equal(e.selected.size, 2, "the selection survives cancelling the preview");
  });
});

const at = (column: number, row: number): [number, number] => [column * 45 - 180 + 1, row === 0 ? 45 : -45];

describe("editor: selection", () => {
  it("plain clicks collect countries and a second click drops one (Unite, Assign and Move border all need several)", () => {
    const e = editor(fake().api);
    e.enter();
    e.clickAt(at(4, 0), false);
    e.clickAt(at(6, 0), false);
    e.clickAt(at(6, 1), true);
    assert.deepEqual([...e.selected].sort(), [2, 3, 4]);
    e.clickAt(at(4, 0), false);
    assert.deepEqual([...e.selected].sort(), [3, 4]);
  });

  it("ignores water in the country layer and reports it", () => {
    const e = editor(fake().api);
    e.enter();
    e.clickAt(at(0, 0), false);
    assert.equal(e.selected.size, 0);
    assert.ok(/Click a country/.test(e.message), e.message);
  });

  it("selects oceans in the ocean layer and not countries", () => {
    const e = editor(fake().api);
    e.enter(); e.setLayer("ocean");
    e.clickAt(at(4, 0), false);
    assert.equal(e.selected.size, 0);
    e.clickAt(at(0, 0), false);
    assert.deepEqual([...e.selected], [1]);
  });

  it("selects islands in the islands layer, several at once", () => {
    const e = editor(fake().api);
    e.enter(); e.setLayer("islands");
    e.clickAt(at(4, 0), true);
    e.clickAt(at(6, 1), true);
    assert.deepEqual([...e.landmasses].sort(), [7, 8]);
    assert.equal(e.selected.size, 0);
  });

  it("a drawn-feature layer is picked one at a time: lasso and box fall back to Click there", () => {
    const e = editor(fake().api);
    e.enter(); e.setTool("lasso"); e.setLayer("islands");
    assert.equal(e.tool, "lasso");
    e.setLayer("river");
    assert.equal(e.tool, "pick");
    e.setTool("draw"); e.setLayer("country");
    assert.equal(e.tool, "pick");
  });

  it("changing layer clears the selection", () => {
    const e = editor(fake().api);
    e.enter(); e.selected.add(2); e.setLayer("islands");
    assert.equal(e.selected.size, 0);
  });
});

describe("editor: operations", () => {
  it("unite sends the chosen countries as they are — adjacency is the server's concern, and non-adjacent ones are allowed", async () => {
    const { api, calls } = fake();
    const e = editor(api);
    e.enter();
    e.selected.add(2); e.selected.add(4);
    await e.unite("Union", null);
    assert.deepEqual(calls[0], ["preview:merge", { ids: [2, 4], name: "Union", keep: null }]);
    assert.equal(e.pending?.op, "merge");
  });

  it("unite can absorb into an existing country", async () => {
    const { api, calls } = fake();
    const e = editor(api);
    e.enter(); e.selected.add(2); e.selected.add(3);
    await e.unite("", 3);
    assert.deepEqual(calls[0]?.[1], { ids: [2, 3], name: "", keep: 3 });
  });

  it("assign sends the chosen islands, to an existing country or a new named one", async () => {
    const { api, calls } = fake();
    const e = editor(api);
    e.enter(); e.setLayer("islands"); e.landmasses.add(7); e.landmasses.add(8);
    await e.assign(null, "Archipelago");
    await e.assign(2, "");
    assert.deepEqual(calls[0], ["preview:assign", { landmasses: [7, 8], target: null, name: "Archipelago" }]);
    assert.deepEqual(calls[1], ["preview:assign", { landmasses: [7, 8], target: 2, name: "" }]);
  });

  it("confirm commits the token, follows the world and selects what was created", async () => {
    const m = model();
    const created = feature(9, "country", "Union");
    const { api } = fake({
      preview: async () => view({ label: "Unite", token: "abc", created: [9], features: [created] }),
      commit: async () => view({ committed: true, created: [9], features: [created], patch: [[4, 2, 2, 3]], stats: { "9": { cells: 6, area: 6, centroid: [0, 0] } }, gone: [2], world: summary(1) }),
    });
    const e = editor(api, m);
    e.enter(); e.selected.add(2); e.selected.add(3);
    await e.unite("Union", null);
    await e.confirm();
    assert.equal(e.pending, null);
    assert.equal(m.summary.revision, 1);
    assert.equal(m.owners[4], 3);
    assert.equal(m.feature(9)?.name, "Union");
    assert.equal(m.stats.has(2), false);
    assert.deepEqual([...e.selected], [9]);
    assert.ok(/Saved/.test(e.message), e.message);
    assert.equal(e.busy, false);
  });

  it("a failed request is reported and leaves Edit usable", async () => {
    const { api } = fake({ preview: async () => { throw new Error("Territories 2 and 3 cannot be united."); } });
    const e = editor(api);
    e.enter(); e.selected.add(2);
    await e.unite("X", null);
    assert.equal(e.error, true);
    assert.ok(/cannot be united/.test(e.message), e.message);
    assert.equal(e.busy, false);
    assert.equal(e.pending, null);
    e.exit();
    assert.equal(e.active, false);
  });

  it("a second request while one is running is ignored", async () => {
    const slow = deferred<ProposalView>();
    let count = 0;
    const { api } = fake({ preview: () => { count++; return slow.promise; } });
    const e = editor(api);
    e.enter(); e.selected.add(2);
    const first = e.unite("A", null);
    await e.unite("B", null);
    slow.resolve(view());
    await first;
    assert.equal(count, 1);
  });

  it("detach sends the cells of the chosen pieces of one territory", async () => {
    const { api, calls } = fake();
    const e = editor(api);
    e.enter(); e.selected.add(2); e.setTool("parts");
    e.hooks().click?.(at(4, 0), { shiftKey: false } as PointerEvent);
    assert.equal(e.parts.length, 1);
    await e.detach("Colony", null);
    const body = calls[0]?.[1] as { id: number; cells: number[]; name: string; target: null };
    assert.equal(body.id, 2);
    assert.equal(body.cells.length, 1);
    assert.equal(body.name, "Colony");
  });

  it("choosing a piece that does not belong to the territory is refused", () => {
    const e = editor(fake().api);
    e.enter(); e.selected.add(2); e.setTool("parts");
    e.hooks().click?.(at(6, 0), { shiftKey: false } as PointerEvent);
    assert.equal(e.parts.length, 0);
    assert.equal(e.error, true);
  });

  it("previewOwners shows the result of the previewed change without touching the world", async () => {
    const m = model();
    const { api } = fake({ preview: async () => view({ patch: [[4, 2, 2, 3]] }) });
    const e = editor(api, m);
    e.enter(); e.selected.add(2); e.selected.add(3);
    await e.unite("U", null);
    const shown = e.previewOwners();
    assert.ok(shown);
    assert.equal(shown![4], 3);
    assert.equal(m.owners[4], 2, "the model is unchanged until the change is confirmed");
  });

  it("properties and delete are applied in one step", async () => {
    const { api, calls } = fake();
    const e = editor(api);
    e.enter();
    await e.setProperties(2, { name: "New" });
    await e.remove(2, false);
    assert.deepEqual(calls.map((c) => c[0]), ["apply:properties", "apply:remove"]);
  });
});

describe("editor: drawing tools", () => {
  it("vertex editing needs exactly one drawn feature", () => {
    const e = editor(fake().api);
    e.enter(); e.setLayer("river");
    e.setTool("vertices");
    assert.equal(e.tool, "pick");
    assert.equal(e.error, true);
  });

  it("vertex editing loads the feature's points and sends them back as an edit of the same feature", async () => {
    const m = model();
    m.features.set(20, { ...feature(20, "country", "river"), type: "river", geometry: { type: "LineString", coordinates: [[0, 0], [10, 10], [20, 0]] } });
    const { api, calls } = fake();
    const e = editor(api, m);
    e.enter(); e.setLayer("river"); e.selected.add(20);
    e.setTool("vertices");
    assert.equal(e.draft.length, 3);
    await e.drawVector({});
    assert.deepEqual(calls[0], ["preview:vector", { type: "river", points: [[0, 0], [10, 10], [20, 0]], meta: {}, id: 20 }]);
  });

  it("cancel from vertex editing returns to picking", () => {
    const m = model();
    m.features.set(20, { ...feature(20, "country", "river"), type: "river", geometry: { type: "LineString", coordinates: [[0, 0], [10, 10]] } });
    const e = editor(fake().api, m);
    e.enter(); e.setLayer("river"); e.selected.add(20); e.setTool("vertices");
    e.cancel();
    assert.equal(e.tool, "pick");
    assert.deepEqual(e.draft, []);
  });
});

describe("editor: lasso selection", () => {
  const reply: SelectReply = { cells: 6, territories: [{ id: 2, cells: 4 }, { id: 3, cells: 1 }, { id: 4, cells: 1 }], landmasses: [] };
  const shape: Array<[number, number]> = [[0, 0], [10, 0], [10, 10]];
  const settle = (): Promise<void> => new Promise((r) => setTimeout(r, 0));

  it("keeps countries that are at least half inside the outline", async () => {
    const e = editor(fake({ select: async () => reply }).api);
    e.enter(); e.setTool("lasso");
    e.gesture = shape.map((p) => [...p] as [number, number]);
    e.hooks().up?.(null, {} as PointerEvent);
    await settle();
    assert.deepEqual([...e.selected].sort(), [2, 3, 4], "Beta and Gamma have 1 of their 2 cells inside: exactly half counts");
  });

  it("in touch mode every country the outline touches is selected", async () => {
    const touching: SelectReply = { cells: 3, territories: [{ id: 2, cells: 1 }, { id: 3, cells: 1 }], landmasses: [] };
    const e = editor(fake({ select: async () => touching }).api);
    e.enter(); e.setTool("lasso"); e.selectMode = "touch";
    e.gesture = shape.map((p) => [...p] as [number, number]);
    e.hooks().up?.(null, {} as PointerEvent);
    await settle();
    assert.deepEqual([...e.selected].sort(), [2, 3]);
  });

  it("in inside mode a touched sliver does not count", async () => {
    const touching: SelectReply = { cells: 3, territories: [{ id: 2, cells: 1 }, { id: 3, cells: 1 }], landmasses: [] };
    const e = editor(fake({ select: async () => touching }).api);
    e.enter(); e.setTool("lasso");
    e.gesture = shape.map((p) => [...p] as [number, number]);
    e.hooks().up?.(null, {} as PointerEvent);
    await settle();
    assert.deepEqual([...e.selected], [3], "Alpha has 1 of 4 cells inside; Beta 1 of 2");
  });
});
