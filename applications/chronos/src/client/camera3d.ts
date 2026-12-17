/** The 3D board's camera and picking: no DOM, no WebGL, so it is tested in ``tests_ts/camera3d.test.ts``.
 *
 *  The board is tilted 30° about its own centre with its far edge raised: the far side is the higher one and the opponent's pieces stand there. The camera looks at the
 *  centre from the near side and may be turned a little (``yaw``, ``pitch``) and moved in and out (``zoom``). Everything on the board (tiles, pieces, marks) is placed in
 *  *board coordinates*: one unit is one tile, the origin is the centre of the board, +X is to the right of the unturned board, +Y towards its far edge (Player 1's home
 *  row is row 0, at +Y) and +Z is up from the playing surface. The model matrix does the tilt, and the half turn that puts the person's own pieces on the near edge. */
import { cameraEye, invert, lookAt, multiply, normalise, perspective, rayThrough, sub, transform, type Mat4, type Pt3, type Ray } from "../../../tools/web/src/math3d.js";

export const TILT = (30 * Math.PI) / 180;
export const FOV = (32 * Math.PI) / 180;
const rad = (deg: number): number => (deg * Math.PI) / 180;

/** Where the camera is: ``yaw`` turns it about the board (0 looks from the near edge), ``pitch`` lifts it above the horizon, ``zoom`` scales how far away it stands. */
export interface View { yaw: number; pitch: number; zoom: number }
export const HOME: Readonly<View> = { yaw: 0, pitch: rad(32), zoom: 1 };
export const LIMITS = { yaw: rad(60), pitchMin: rad(6), pitchMax: rad(78), zoomMin: 0.5, zoomMax: 2.4 };

export function clampView(v: View): View {
  return { yaw: Math.max(-LIMITS.yaw, Math.min(LIMITS.yaw, v.yaw)), pitch: Math.max(LIMITS.pitchMin, Math.min(LIMITS.pitchMax, v.pitch)), zoom: Math.max(LIMITS.zoomMin, Math.min(LIMITS.zoomMax, v.zoom)) };
}

// ------------------------------------------------------------------------------------------------------------------------------------ matrices (column-major)
export function translation(x: number, y: number, z: number): Mat4 { const m = new Float32Array(16); m[0] = m[5] = m[10] = m[15] = 1; m[12] = x; m[13] = y; m[14] = z; return m; }
export function rotationX(a: number): Mat4 { const m = new Float32Array(16); const c = Math.cos(a), s = Math.sin(a); m[0] = 1; m[5] = c; m[6] = s; m[9] = -s; m[10] = c; m[15] = 1; return m; }
export function rotationZ(a: number): Mat4 { const m = new Float32Array(16); const c = Math.cos(a), s = Math.sin(a); m[0] = c; m[1] = s; m[4] = -s; m[5] = c; m[10] = 1; m[15] = 1; return m; }
export function uniformScale(k: number): Mat4 { const m = new Float32Array(16); m[0] = m[5] = m[10] = k; m[15] = 1; return m; }

/** The board's place in the world: turned half a turn when the person's own side is row 0 (``flip``), then tilted so that the far edge (+Y) rises. */
export function boardModel(flip: boolean, tilt = TILT): Mat4 { return multiply(rotationX(tilt), rotationZ(flip ? Math.PI : 0)); }

/** The matrix that puts a piece (standing on its own origin, facing +Y) where it stands on the board: ``yaw`` turns it about the vertical. */
export function pieceMatrix(model: Mat4, x: number, y: number, z: number, yaw: number, scale: number): Mat4 {
  return multiply(model, multiply(translation(x, y, z), multiply(rotationZ(yaw), uniformScale(scale))));
}

export interface Frame { view: Mat4; projection: Mat4; viewProjection: Mat4; eye: Pt3; model: Mat4; modelInverse: Mat4; distance: number }

/** The far corners of what has to fit on screen: the frame of the board, and the tallest piece standing on it. */
function extent(size: number, frame: number, top: number): Pt3[] {
  const e = size / 2 + frame;
  const out: Pt3[] = [];
  for (const x of [-e, e]) for (const y of [-e, e]) for (const z of [-0.3, top]) out.push([x, y, z]);
  return out;
}

/** The nearest distance at which the whole board (with its frame, and pieces standing on it) fits within ``margin`` of the middle of the view. */
export function fitDistance(view: Pick<View, "yaw" | "pitch">, size: number, frame: number, top: number, aspect: number, flip: boolean, margin = 0.9): number {
  const model = boardModel(flip);
  const f = normalise(sub([0, 0, 0], cameraEye({ yaw: view.yaw, pitch: view.pitch, distance: 1, target: [0, 0, 0], ortho: false })));
  const s = normalise([f[1], -f[0], 0]);                                                  // f x Z, the camera's right
  const u: Pt3 = [s[1] * f[2] - s[2] * f[1], s[2] * f[0] - s[0] * f[2], s[0] * f[1] - s[1] * f[0]];   // s x f
  const t = Math.tan(FOV / 2);
  let d = 1;
  for (const p of extent(size, frame, top)) {
    const [wx, wy, wz] = transform(model, p);
    const depthOffset = f[0] * wx + f[1] * wy + f[2] * wz;                                // how far past the target the point lies along the view
    const cx = Math.abs(s[0] * wx + s[1] * wy + s[2] * wz), cy = Math.abs(u[0] * wx + u[1] * wy + u[2] * wz);
    d = Math.max(d, cx / (margin * t * aspect) - depthOffset, cy / (margin * t) - depthOffset);
  }
  return d;
}

/** Every matrix the renderer and the picker need for a view of a board of ``size`` tiles in a window of the given aspect ratio. */
export function frameFor(view: View, size: number, frame: number, top: number, aspect: number, flip: boolean): Frame {
  const v = clampView(view);
  const distance = fitDistance(v, size, frame, top, aspect, flip) * v.zoom;
  const eye = cameraEye({ yaw: v.yaw, pitch: v.pitch, distance, target: [0, 0, 0], ortho: false });
  const viewM = lookAt(eye, [0, 0, 0], [0, 0, 1]);
  const projection = perspective(FOV, Math.max(0.1, aspect), Math.max(distance * 0.05, 0.05), distance + size * 3);
  const model = boardModel(flip);
  return { view: viewM, projection, viewProjection: multiply(projection, viewM), eye, model, modelInverse: invert(model) ?? new Float32Array(16), distance };
}

// ------------------------------------------------------------------------------------------------------------------------------------ picking
/** The ray through a point of the view (``ndcX``, ``ndcY`` in -1..1), in board coordinates. */
export function boardRay(frame: Frame, ndcX: number, ndcY: number): Ray | null {
  const ray = rayThrough(frame.viewProjection, ndcX, ndcY);
  if (!ray) return null;
  const a = transform(frame.modelInverse, ray.origin);
  const b = transform(frame.modelInverse, [ray.origin[0] + ray.dir[0], ray.origin[1] + ray.dir[1], ray.origin[2] + ray.dir[2]]);
  return { origin: [a[0], a[1], a[2]], dir: normalise([b[0] - a[0], b[1] - a[1], b[2] - a[2]]) };
}

/** Where a board-coordinate ray meets the plane at height ``z`` (the playing surface), or null. */
export function hitSurface(ray: Ray, z: number): { x: number; y: number } | null {
  if (Math.abs(ray.dir[2]) < 1e-9) return null;
  const t = (z - ray.origin[2]) / ray.dir[2];
  if (t < 0) return null;
  return { x: ray.origin[0] + ray.dir[0] * t, y: ray.origin[1] + ray.dir[1] * t };
}

/** The distance along the ray to a vertical cylinder standing at (cx, cy) from height ``z0`` to ``z1`` (side or lid), or null. */
export function hitCylinder(ray: Ray, cx: number, cy: number, radius: number, z0: number, z1: number): number | null {
  let best: number | null = null;
  const ox = ray.origin[0] - cx, oy = ray.origin[1] - cy;
  const a = ray.dir[0] * ray.dir[0] + ray.dir[1] * ray.dir[1];
  if (a > 1e-12) {
    const b = 2 * (ox * ray.dir[0] + oy * ray.dir[1]);
    const c = ox * ox + oy * oy - radius * radius;
    const disc = b * b - 4 * a * c;
    if (disc >= 0) {
      const root = Math.sqrt(disc);
      for (const t of [(-b - root) / (2 * a), (-b + root) / (2 * a)]) {
        const z = ray.origin[2] + ray.dir[2] * t;
        if (t >= 0 && z >= z0 && z <= z1 && (best === null || t < best)) best = t;
      }
    }
  }
  if (Math.abs(ray.dir[2]) > 1e-9) {
    const t = (z1 - ray.origin[2]) / ray.dir[2];
    if (t >= 0) {
      const x = ray.origin[0] + ray.dir[0] * t - cx, y = ray.origin[1] + ray.dir[1] * t - cy;
      if (x * x + y * y <= radius * radius && (best === null || t < best)) best = t;
    }
  }
  return best;
}

// ------------------------------------------------------------------------------------------------------------------------------------ tiles
/** Board coordinates of the middle of a tile. */
export function tileCentre(size: number, row: number, col: number): { x: number; y: number } { return { x: col - (size - 1) / 2, y: (size - 1) / 2 - row }; }
/** The tile under a point of the playing surface, or null outside the tiles. */
export function tileAt(size: number, x: number, y: number): { row: number; col: number } | null {
  const col = Math.floor(x + size / 2), row = Math.floor(size / 2 - y);
  return col < 0 || row < 0 || col >= size || row >= size ? null : { row, col };
}

/** Where a point in board coordinates falls on screen (CSS pixels from the top-left of a ``width`` x ``height`` view); ``depth`` is its clip depth (< 1 in front). */
export function project(frame: Frame, p: Pt3, width: number, height: number): { x: number; y: number; depth: number; visible: boolean } {
  const [cx, cy, cz, cw] = transform(multiply(frame.viewProjection, frame.model), p);
  const w = cw || 1;
  return { x: ((cx / w) * 0.5 + 0.5) * width, y: (1 - ((cy / w) * 0.5 + 0.5)) * height, depth: cz / w, visible: cw > 0 };
}
