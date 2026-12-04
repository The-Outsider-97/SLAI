/** Pure helpers shared by the views: run-length decoding, patches, the date line, cells and colours. No DOM, so they run under ``node --test``. */
import type { LonLat, PatchRun } from "./types.js";

/** ``[count, value, count, value, ...]`` little-endian uint32, as ``/api/world/owners`` sends it. */
export function decodeRle(buffer: ArrayBuffer, length: number): Uint32Array {
  const pairs = new Uint32Array(buffer, 0, buffer.byteLength >> 2);
  const out = new Uint32Array(length);
  let at = 0;
  for (let i = 0; i + 1 < pairs.length; i += 2) {
    const n = pairs[i] as number, v = pairs[i + 1] as number;
    if (at + n > length) throw new Error("The map data is longer than the map.");
    out.fill(v, at, at + n);
    at += n;
  }
  if (at !== length) throw new Error("The map data is shorter than the map.");
  return out;
}

/** Apply (or, with ``forward`` false, undo) the runs ``[start, count, old, new]`` in place. */
export function applyPatch(flat: Uint32Array, runs: readonly PatchRun[], forward: boolean): void {
  for (const [start, count, old, now] of runs) flat.fill(forward ? now : old, start, start + count);
}

export const wrapX = (x: number, w: number): number => ((x % w) + w) % w;

/** The cell (flat index) under a longitude/latitude. */
export function cellOf(lon: number, lat: number, w: number, h: number): number {
  const x = wrapX(Math.floor((lon + 180) / 360 * w), w);
  const y = Math.min(h - 1, Math.max(0, Math.floor((90 - lat) / 180 * h)));
  return y * w + x;
}

export const lonLatOfCell = (cell: number, w: number, h: number): LonLat => [((cell % w) + 0.5) / w * 360 - 180, 90 - (Math.floor(cell / w) + 0.5) / h * 180];

/** Longitudes shifted by whole turns so neighbouring points are never more than 180° apart (how the server reads a path across the date line). */
export function unwrapPath(points: readonly LonLat[]): LonLat[] {
  const out: LonLat[] = [];
  for (const [lon, lat] of points) {
    let x = lon;
    const last = out[out.length - 1];
    if (last) { while (x - last[0] > 180) x -= 360; while (x - last[0] < -180) x += 360; }
    out.push([x, lat]);
  }
  return out;
}

/** Back into -180..180 for sending: the server wants longitudes in range and unwraps them itself. */
export const wrapLon = (lon: number): number => ((((lon + 180) % 360) + 360) % 360) - 180;

export function simplify(points: readonly LonLat[], minDegrees: number): LonLat[] {
  const out: LonLat[] = [];
  for (const p of points) {
    const last = out[out.length - 1];
    if (!last || Math.hypot(p[0] - last[0], p[1] - last[1]) >= minDegrees) out.push(p);
  }
  return out;
}

/** Ray casting on already unwrapped coordinates. */
export function insidePolygon(point: LonLat, polygon: readonly LonLat[]): boolean {
  let inside = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const a = polygon[i] as LonLat, b = polygon[j] as LonLat;
    if ((a[1] > point[1]) !== (b[1] > point[1]) && point[0] < (b[0] - a[0]) * (point[1] - a[1]) / (b[1] - a[1]) + a[0]) inside = !inside;
  }
  return inside;
}

/** Shortest distance from ``p`` to the segment ``a``–``b`` in degrees (planar, after unwrapping). */
export function distanceToSegment(p: LonLat, a: LonLat, b: LonLat): number {
  const dx = b[0] - a[0], dy = b[1] - a[1], len2 = dx * dx + dy * dy;
  const t = len2 === 0 ? 0 : Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2));
  return Math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy));
}

/** Smallest longitude difference, so a point just across the date line is near. */
export const lonGap = (a: number, b: number): number => { const d = Math.abs(a - b) % 360; return d > 180 ? 360 - d : d; };

// ------------------------------------------------------------------------------------------------------------------------------- colours
export const rgba = (r: number, g: number, b: number, a = 255): number => ((a << 24) | (b << 16) | (g << 8) | r) >>> 0;   // little-endian ImageData word

export function hexToRgb(hex: string): [number, number, number] {
  const n = Number.parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/** A pleasant, stable colour for a territory id (golden-angle hues, so neighbours rarely match). */
export function territoryColor(id: number): [number, number, number] {
  const hue = (id * 137.508) % 360, s = 0.42 + ((id * 7) % 5) * 0.05, l = 0.58 + ((id * 13) % 4) * 0.04;
  const c = (1 - Math.abs(2 * l - 1)) * s, x = c * (1 - Math.abs(((hue / 60) % 2) - 1)), m = l - c / 2;
  const [r, g, b] = hue < 60 ? [c, x, 0] : hue < 120 ? [x, c, 0] : hue < 180 ? [0, c, x] : hue < 240 ? [0, x, c] : hue < 300 ? [x, 0, c] : [c, 0, x];
  return [Math.round((r + m) * 255), Math.round((g + m) * 255), Math.round((b + m) * 255)];
}

export const mix = (a: readonly number[], b: readonly number[], t: number): [number, number, number] =>
  [0, 1, 2].map((i) => Math.round((a[i] as number) * (1 - t) + (b[i] as number) * t)) as [number, number, number];
