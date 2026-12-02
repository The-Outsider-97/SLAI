import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { applyPatch, cellOf, decodeRle, distanceToSegment, insidePolygon, lonGap, lonLatOfCell, unwrapPath, wrapLon } from "../src/client/codec.js";
import { floodPart } from "../src/client/components.js";
import { layoutLabels, textureSize } from "../src/client/view.js";

const rle = (...pairs: number[]): ArrayBuffer => Uint32Array.from(pairs).buffer;

describe("run-length decoding", () => {
  it("expands [count, value] pairs", () => {
    assert.deepEqual([...decodeRle(rle(3, 7, 2, 1), 5)], [7, 7, 7, 1, 1]);
  });
  it("refuses data that does not fit the map, in either direction", () => {
    assert.throws(() => decodeRle(rle(6, 1), 5), /longer/);
    assert.throws(() => decodeRle(rle(3, 1), 5), /shorter/);
  });
});

describe("patches", () => {
  it("apply forward and backward, exactly undoing each other", () => {
    const a = Uint32Array.from([1, 1, 2, 2, 3, 3]);
    const before = a.slice();
    applyPatch(a, [[0, 2, 1, 5], [4, 2, 3, 6]], true);
    assert.deepEqual([...a], [5, 5, 2, 2, 6, 6]);
    applyPatch(a, [[0, 2, 1, 5], [4, 2, 3, 6]], false);
    assert.deepEqual([...a], [...before]);
  });
});

describe("cells and the date line", () => {
  it("maps a longitude and latitude to the cell under it and back to its centre", () => {
    const w = 8, h = 4;
    assert.equal(cellOf(-179, 89, w, h), 0);
    assert.equal(cellOf(179, -89, w, h), w * h - 1);
    const [lon, lat] = lonLatOfCell(cellOf(10, 20, w, h), w, h);
    assert.equal(cellOf(lon, lat, w, h), cellOf(10, 20, w, h));
  });
  it("wraps longitudes past the date line", () => {
    assert.equal(cellOf(181, 0, 8, 4), cellOf(-179, 0, 8, 4));
    assert.equal(wrapLon(190), -170);
    assert.equal(wrapLon(-190), 170);
    assert.equal(wrapLon(540), -180);
  });
  it("unwraps a path across the date line so it stays continuous", () => {
    assert.deepEqual(unwrapPath([[170, 0], [-175, 5]]), [[170, 0], [185, 5]]);
    assert.deepEqual(unwrapPath([[-170, 0], [175, 5]]), [[-170, 0], [-185, 5]]);
  });
  it("measures the gap between longitudes the short way round", () => {
    assert.equal(lonGap(179, -179), 2);
    assert.equal(lonGap(10, 30), 20);
  });
});

describe("geometry", () => {
  it("tells inside from outside", () => {
    const square: Array<[number, number]> = [[0, 0], [10, 0], [10, 10], [0, 10]];
    assert.equal(insidePolygon([5, 5], square), true);
    assert.equal(insidePolygon([15, 5], square), false);
  });
  it("measures distance to a segment, including past its ends", () => {
    assert.equal(distanceToSegment([5, 3], [0, 0], [10, 0]), 3);
    assert.equal(distanceToSegment([13, 4], [0, 0], [10, 0]), 5);
    assert.equal(distanceToSegment([1, 1], [2, 2], [2, 2]), Math.SQRT2);
  });
});

describe("pieces of a territory", () => {
  // 6x2: owner 1 holds columns 0-1 and column 5 (joined to column 0 across the date line); owner 2 holds columns 2-4.
  const owners = Uint32Array.from([1, 1, 2, 2, 2, 1, 1, 1, 2, 2, 2, 1]);
  it("floods one connected piece and crosses the date line", () => {
    assert.deepEqual([...floodPart(owners, 6, 2, 0)].sort((a, b) => a - b), [0, 1, 5, 6, 7, 11]);
  });
  it("does not leak into another owner", () => {
    assert.deepEqual([...floodPart(owners, 6, 2, 3)].sort((a, b) => a - b), [2, 3, 4, 8, 9, 10]);
  });
  it("keeps separate pieces apart", () => {
    const split = Uint32Array.from([1, 2, 1, 1, 2, 1]);                  // 6x1: cells 0 and 2-3 and 5 — with wrapping, 5 joins 0
    assert.deepEqual([...floodPart(split, 6, 1, 2)].sort(), [2, 3]);
    assert.deepEqual([...floodPart(split, 6, 1, 5)].sort((a, b) => a - b), [0, 5]);
  });
});

describe("view helpers", () => {
  it("never asks for a picture the graphics card cannot hold", () => {
    assert.equal(textureSize("auto", 16384), 2048);
    assert.equal(textureSize("4096", 2048), 2048);
    assert.equal(textureSize("4096", 16384), 4096);
    assert.throws(() => textureSize("1024", 512), /1K/);
  });
  it("places the biggest names first and drops any that would overlap", () => {
    const labels = [{ name: "Small", lonLat: [0, 0] as [number, number], rank: 1 }, { name: "Big", lonLat: [0, 0] as [number, number], rank: 9 }, { name: "Far", lonLat: [90, 0] as [number, number], rank: 2 }];
    const placed = layoutLabels(labels, (l) => [l.lonLat[0], l.lonLat[1]], 20, 10);
    assert.deepEqual(placed.map((p) => p.name), ["Big", "Far"]);
  });
  it("hides a name whose place says it is off the planet", () => {
    assert.deepEqual(layoutLabels([{ name: "Hidden", lonLat: [0, 0], rank: 1 }], () => null, 1, 1), []);
  });
});
