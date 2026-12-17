import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { transform } from "../../tools/web/src/math3d.js";
import { HOME, LIMITS, TILT, boardModel, boardRay, clampView, frameFor, hitCylinder, hitSurface, project, tileAt, tileCentre } from "../src/client/camera3d.js";

const SURFACE = 0.225, FRAME = 0.35, TOP = 0.9;

describe("the tilt", () => {
  it("is 30 degrees", () => { assert.ok(Math.abs(TILT - Math.PI / 6) < 1e-12); });
  it("raises the far edge, whichever side the person sits on", () => {
    // unflipped: the far edge is board +Y; flipped (the person plays Player 1, whose home row is +Y): the far edge is board -Y
    const up = transform(boardModel(false), [0, 1, 0]), down = transform(boardModel(false), [0, -1, 0]);
    assert.ok(up[2] > 0.49 && down[2] < -0.49);
    assert.ok(Math.abs(up[2] - Math.sin(TILT)) < 1e-6);
    const flipped = transform(boardModel(true), [0, -1, 0]);
    assert.ok(flipped[2] > 0.49, "the opponent's side is the high one");
    assert.ok(transform(boardModel(true), [0, 1, 0])[1] < 0, "the person's own home row is on the near side");
  });
});

describe("the view", () => {
  it("keeps the camera within its limits", () => {
    const v = clampView({ yaw: 9, pitch: -9, zoom: 99 });
    assert.equal(v.yaw, LIMITS.yaw); assert.equal(v.pitch, LIMITS.pitchMin); assert.equal(v.zoom, LIMITS.zoomMax);
    assert.deepEqual(clampView({ ...HOME }), { ...HOME });
  });
  it("fits the whole board, frame and pieces on screen at any window shape", () => {
    for (const size of [9, 11, 13]) for (const flip of [false, true]) for (const aspect of [0.7, 1, 1.6, 2.4]) {
      const w = 800 * aspect, h = 800;
      const f = frameFor({ ...HOME }, size, FRAME, TOP, aspect, flip);
      const e = size / 2 + FRAME;
      for (const [x, y, z] of [[-e, -e, 0], [e, -e, 0], [-e, e, 0], [e, e, 0], [-e, -e, TOP], [e, e, TOP]] as Array<[number, number, number]>) {
        const p = project(f, [x, y, z], w, h);
        assert.ok(p.visible && p.x >= 0 && p.x <= w && p.y >= 0 && p.y <= h, `size ${size} flip ${flip} aspect ${aspect}: corner ${x},${y},${z} at ${p.x},${p.y}`);
      }
    }
  });
  it("puts the person's own home row at the bottom of the screen and the opponent's at the top", () => {
    for (const [flip, ownRow, theirRow] of [[true, 0, 8], [false, 8, 0]] as const) {
      const f = frameFor({ ...HOME }, 9, FRAME, TOP, 1.5, flip);
      const own = tileCentre(9, ownRow, 4), their = tileCentre(9, theirRow, 4);
      assert.ok(project(f, [own.x, own.y, SURFACE], 1200, 800).y > project(f, [their.x, their.y, SURFACE], 1200, 800).y, `flip ${flip}`);
    }
  });
  it("makes the far edge look narrower (perspective) and higher", () => {
    const f = frameFor({ ...HOME }, 9, FRAME, TOP, 1.5, false);
    const near = project(f, [-4.5, -4.5, SURFACE], 1200, 800), nearR = project(f, [4.5, -4.5, SURFACE], 1200, 800);
    const far = project(f, [-4.5, 4.5, SURFACE], 1200, 800), farR = project(f, [4.5, 4.5, SURFACE], 1200, 800);
    assert.ok(nearR.x - near.x > farR.x - far.x);
    assert.ok(far.y < near.y);
  });
});

describe("picking", () => {
  it("finds the tile under every tile's own centre, from either side and from a turned view", () => {
    for (const size of [9, 13]) for (const flip of [false, true]) for (const view of [{ ...HOME }, { yaw: 0.4, pitch: 0.7, zoom: 0.8 }]) {
      const w = 1000, h = 700;
      const f = frameFor(view, size, FRAME, TOP, w / h, flip);
      for (let row = 0; row < size; row++) for (let col = 0; col < size; col++) {
        const c = tileCentre(size, row, col);
        const p = project(f, [c.x, c.y, SURFACE], w, h);
        const ray = boardRay(f, (p.x / w) * 2 - 1, 1 - (p.y / h) * 2);
        assert.ok(ray);
        const at = hitSurface(ray, SURFACE);
        assert.ok(at);
        assert.deepEqual(tileAt(size, at.x, at.y), { row, col }, `size ${size} flip ${flip} tile ${row},${col}`);
      }
    }
  });
  it("maps tiles to board coordinates and back, row 0 at +Y and column 0 at -X", () => {
    assert.deepEqual(tileCentre(9, 0, 0), { x: -4, y: 4 });
    assert.deepEqual(tileCentre(9, 8, 8), { x: 4, y: -4 });
    assert.deepEqual(tileAt(9, -4.4, 4.4), { row: 0, col: 0 });
    assert.equal(tileAt(9, 4.6, 0), null);
    assert.equal(tileAt(9, 0, -4.6), null);
  });
  it("hits a standing piece on its side or its lid and misses beside it", () => {
    const down = { origin: [0.1, 0.1, 5] as [number, number, number], dir: [0, 0, -1] as [number, number, number] };
    assert.ok(Math.abs((hitCylinder(down, 0, 0, 0.4, 0.2, 0.5) ?? 0) - 4.5) < 1e-9);
    assert.equal(hitCylinder({ ...down, origin: [0.9, 0.1, 5] }, 0, 0, 0.4, 0.2, 0.5), null);
    const side = { origin: [-3, 0, 0.3] as [number, number, number], dir: [1, 0, 0] as [number, number, number] };
    assert.ok(Math.abs((hitCylinder(side, 0, 0, 0.4, 0.2, 0.5) ?? 0) - 2.6) < 1e-9);
    assert.equal(hitCylinder({ ...side, origin: [-3, 0, 0.8] }, 0, 0, 0.4, 0.2, 0.5), null);
  });
});
