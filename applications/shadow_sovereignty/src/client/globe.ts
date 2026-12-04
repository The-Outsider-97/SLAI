/** The planet: a WebGL2 ray-cast globe with the Moon, the Sun and the atmosphere, an orbit camera, and picking that turns a pointer position into a
 *  longitude/latitude. The picture comes from the shared shader (``shader.ts``); the political overlay arrives as a canvas texture. */
import { add, cameraEye, cross, normalise, scaleV, sub, dot, type Camera, type Pt3 } from "../../../tools/web/src/math3d.js";
import { clamp } from "../../../tools/web/src/util.js";
import { h } from "../../../tools/web/src/dom.js";
import { FRAGMENT, VERTEX } from "./shader.js";
import type { LonLat } from "./types.js";
import { layoutLabels, loadImage, MAP_ASSETS, textureSize, type Label, type MapView, type PointerHooks, type SceneSettings } from "./view.js";

const TAU = Math.PI * 2;
const HALF_FOV = Math.PI / 8;
const SUN: Pt3 = [-8, -9, 4];
const IMAGE_UNITS = ["albedoTex", "normalTex", "heightTex", "borderTex", "maskTex"] as const;

export const turn = (p: Pt3, a: number): Pt3 => { const c = Math.cos(a), s = Math.sin(a); return [c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]]; };

/** Longitude/latitude of the point of the planet a ray meets, or ``null``. ``rotation`` is how far the planet has turned. */
export function pickSphere(origin: Pt3, dir: Pt3, rotation: number): LonLat | null {
  const b = dot(origin, dir), disc = b * b - dot(origin, origin) + 1;
  if (disc < 0) return null;
  const t = -b - Math.sqrt(disc);
  if (t <= 0) return null;
  const p = add(origin, scaleV(dir, t)), q = turn(p, -rotation);
  return [Math.atan2(q[1], q[0]) * 180 / Math.PI, Math.asin(clamp(q[2], -1, 1)) * 180 / Math.PI];
}

/** A point on the unit sphere for a longitude/latitude, carried round with the planet. */
export function surfacePoint([lon, lat]: LonLat, rotation: number): Pt3 {
  const lo = lon * Math.PI / 180, la = lat * Math.PI / 180;
  return turn([Math.cos(la) * Math.cos(lo), Math.cos(la) * Math.sin(lo), Math.sin(la)], rotation);
}

export function basis(cam: Camera): { eye: Pt3; forward: Pt3; right: Pt3; up: Pt3 } {
  const eye = cameraEye(cam), forward = normalise(sub(cam.target, eye)), right = normalise(cross(forward, [0, 0, 1])), up = cross(right, forward);
  return { eye, forward, right, up };
}

interface Scene {
  cam: Camera; rotation: number; time: number; orbit: number; mode: 0 | 1 | 2; borders: boolean; overlay: boolean; moon: Pt3; quality: "low" | "high";
}

class Renderer {
  readonly gl: WebGL2RenderingContext;
  readonly maxTexture: number;
  private readonly program: WebGLProgram;
  private readonly buffer: WebGLBuffer;
  private readonly shaders: WebGLShader[] = [];
  private readonly textures = new Map<string, WebGLTexture>();
  private readonly locations = new Map<string, WebGLUniformLocation | null>();

  constructor(readonly canvas: HTMLCanvasElement) {
    const gl = canvas.getContext("webgl2", { antialias: false, alpha: false, powerPreference: "high-performance" });
    if (!gl) throw new Error("WebGL2 is unavailable here. The flat map works without it; turn on hardware acceleration to see the globe.");
    this.gl = gl;
    const compile = (type: number, source: string): WebGLShader => {
      const shader = gl.createShader(type);
      if (!shader) throw new Error("The graphics card could not create a shader.");
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader) ?? "The globe shader did not compile.");
      this.shaders.push(shader);
      return shader;
    };
    const program = gl.createProgram();
    if (!program) throw new Error("The graphics card could not create a program.");
    gl.attachShader(program, compile(gl.VERTEX_SHADER, VERTEX));
    gl.attachShader(program, compile(gl.FRAGMENT_SHADER, FRAGMENT));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program) ?? "The globe program did not link.");
    gl.useProgram(program);
    this.program = program;
    const buffer = gl.createBuffer();
    if (!buffer) throw new Error("The graphics card could not create a buffer.");
    this.buffer = buffer;
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    const at = gl.getAttribLocation(program, "position");
    gl.enableVertexAttribArray(at);
    gl.vertexAttribPointer(at, 2, gl.FLOAT, false, 0, 0);
    this.maxTexture = gl.getParameter(gl.MAX_TEXTURE_SIZE) as number;
    const blank = document.createElement("canvas");
    blank.width = blank.height = 1;
    this.texture("editTex", blank, 6);
    this.texture("idTex", blank, 5, true);                                  // the shader still samples it; the overlay carries the selection now
  }

  private location(name: string): WebGLUniformLocation | null {
    if (!this.locations.has(name)) this.locations.set(name, this.gl.getUniformLocation(this.program, name));
    return this.locations.get(name) ?? null;
  }

  texture(name: string, source: TexImageSource, unit: number, nearest = false): void {
    const g = this.gl;
    let tex = this.textures.get(name);
    if (!tex) { tex = g.createTexture() ?? undefined; if (!tex) throw new Error("The graphics card is out of textures."); this.textures.set(name, tex); }
    g.activeTexture(g.TEXTURE0 + unit);
    g.bindTexture(g.TEXTURE_2D, tex);
    g.pixelStorei(g.UNPACK_FLIP_Y_WEBGL, false);
    g.texImage2D(g.TEXTURE_2D, 0, g.RGBA, g.RGBA, g.UNSIGNED_BYTE, source);
    g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_S, g.REPEAT);
    g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_T, g.CLAMP_TO_EDGE);
    g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MIN_FILTER, nearest ? g.NEAREST : g.LINEAR);
    g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MAG_FILTER, nearest ? g.NEAREST : g.LINEAR);
    g.uniform1i(this.location(name), unit);
  }

  render(s: Scene): void {
    const g = this.gl, dpr = Math.min(window.devicePixelRatio || 1, s.quality === "low" ? 1 : 1.7);
    const w = Math.max(1, Math.round(this.canvas.clientWidth * dpr)), hgt = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== hgt) { this.canvas.width = w; this.canvas.height = hgt; }
    g.viewport(0, 0, w, hgt);
    g.uniform2f(this.location("resolution"), w, hgt);
    const b = basis(s.cam);
    g.uniform3fv(this.location("eye"), b.eye);
    g.uniform3fv(this.location("right"), b.right);
    g.uniform3fv(this.location("up"), b.up);
    g.uniform3fv(this.location("forward"), b.forward);
    g.uniform3fv(this.location("sun"), SUN);
    g.uniform3fv(this.location("moon"), s.moon);
    g.uniform1f(this.location("rotation"), s.rotation);
    g.uniform1f(this.location("moonRotation"), s.orbit + Math.PI);
    g.uniform1f(this.location("time"), s.time);
    g.uniform1i(this.location("mode"), s.mode);
    g.uniform1i(this.location("selected"), 0);
    g.uniform1i(this.location("hovered"), 0);
    g.uniform1i(this.location("showBorders"), Number(s.borders));
    g.uniform1i(this.location("showMoon"), 1);
    g.uniform1i(this.location("atmosphere"), 1);
    g.uniform1i(this.location("clouds"), 0);
    g.uniform1i(this.location("tidal"), 1);
    g.uniform1i(this.location("editActive"), Number(s.overlay));
    g.drawArrays(g.TRIANGLES, 0, 3);
  }

  dispose(): void {
    const g = this.gl;
    for (const t of this.textures.values()) g.deleteTexture(t);
    g.deleteBuffer(this.buffer);
    for (const sh of this.shaders) g.deleteShader(sh);
    g.deleteProgram(this.program);
  }
}

export class GlobeView implements MapView {
  readonly kind = "globe" as const;
  readonly element: HTMLElement;
  readonly surface: HTMLCanvasElement;
  hooks: PointerHooks = {};
  private readonly labelLayer: HTMLElement;
  private renderer: Renderer;
  private overlay: HTMLCanvasElement | null = null;
  private labels: readonly Label[] = [];
  private settings: SceneSettings = { surface: "albedo", quality: "auto", originalBorders: true, labels: true };
  private cam: Camera = { yaw: 0, pitch: 0.27, distance: 3.65, target: [0, 0, 0], ortho: false };
  private target = { yaw: 0, pitch: 0.27, distance: 3.65 };
  private focusAt: LonLat | null = null;
  private rotation = 0;
  private orbit = -0.4;
  private time = 0;
  private locked = false;
  private visible = true;
  private frame = 0;
  private last = 0;
  private lastLabels = 0;
  private request = 0;
  private spinning = false;
  private readonly pointers = new Map<number, [number, number]>();
  private captured = false;
  private dragStart: [number, number] | null = null;
  private moved = false;
  private pinch = 0;

  constructor() {
    this.surface = h("canvas", { class: "globe-canvas", tabindex: 0, attrs: { "aria-label": "Planet: drag to orbit, scroll to zoom, click to select. Arrow keys orbit; plus and minus zoom." } });
    this.labelLayer = h("div", { class: "map-labels", attrs: { "aria-hidden": "true" } });
    this.element = h("div", { class: "view view-globe" }, this.surface, this.labelLayer);
    this.renderer = new Renderer(this.surface);                               // throws when WebGL2 is unavailable; the caller then uses the flat map
    this.bind();
    this.frame = requestAnimationFrame((t) => this.tick(t));
  }

  // ------------------------------------------------------------------------------------------------------------------------------- scene
  setOverlay(canvas: HTMLCanvasElement | null): void {
    this.overlay = canvas;
    if (canvas) this.renderer.texture("editTex", canvas, 6);
  }

  overlayChanged(): void { if (this.overlay) this.renderer.texture("editTex", this.overlay, 6); }

  setLabels(labels: readonly Label[]): void { this.labels = labels; }

  setSpin(on: boolean): void { this.spinning = on; }

  async configure(settings: SceneSettings): Promise<void> {
    this.settings = settings;
    const request = ++this.request;
    const size = textureSize(settings.quality, this.renderer.maxTexture);
    const base = settings.surface === "physical" ? "physical" : "albedo";
    const names = [`${base}-${size}.png`, `normal-${size}.png`, `height-${size}.png`, `borders-${size}.png`, `mask-${size}.png`];
    const images = await Promise.all(names.map((n) => loadImage(`${MAP_ASSETS}/${n}`)));
    if (request !== this.request) return;
    images.forEach((image, i) => this.renderer.texture(IMAGE_UNITS[i] as string, image, i));
  }

  degreesPerPixel(): number { return (2 * Math.tan(HALF_FOV) * Math.max(0.05, this.cam.distance - 1) / Math.max(1, this.surface.clientHeight)) * 180 / Math.PI; }

  focus([lon, lat]: LonLat, closeness = 2.2): void {
    this.focusAt = [lon, lat];
    this.target.distance = closeness;
  }

  home(): void { this.focusAt = null; this.target = { yaw: 0, pitch: 0.27, distance: 3.65 }; }

  zoomBy(factor: number): void { this.target.distance = clamp(this.target.distance / factor, 1.06, 40); }

  lock(locked: boolean): void { this.locked = locked; if (locked) this.focusAt = null; }

  show(visible: boolean): void {
    this.visible = visible;
    this.element.hidden = !visible;
    if (visible && !this.frame) { this.last = 0; this.frame = requestAnimationFrame((t) => this.tick(t)); }
  }

  dispose(): void {
    cancelAnimationFrame(this.frame);
    this.frame = 0;
    this.renderer.dispose();
  }

  private mode(): 0 | 1 | 2 { return this.settings.surface === "height" ? 1 : this.settings.surface === "normal" ? 2 : 0; }

  private tick(ms: number): void {
    this.frame = 0;
    if (!this.visible) return;
    const dt = this.last ? Math.max(0, (ms - this.last) / 1000) : 0;
    this.last = ms;
    this.time += dt;
    if (this.spinning) this.rotation = (this.rotation + dt * 0.035) % TAU;
    this.orbit = (this.orbit + dt * 0.09) % TAU;
    if (this.focusAt) {
      this.target.yaw = (this.focusAt[0] / 360) * TAU + this.rotation + Math.PI / 2;
      this.target.pitch = clamp(this.focusAt[1] * Math.PI / 180, -1.52, 1.52);
    }
    const damping = 1 - Math.exp(-dt * 9), delta = Math.atan2(Math.sin(this.target.yaw - this.cam.yaw), Math.cos(this.target.yaw - this.cam.yaw));
    this.cam.yaw += delta * damping;
    this.cam.pitch += (this.target.pitch - this.cam.pitch) * damping;
    this.cam.distance += (this.target.distance - this.cam.distance) * damping;
    const r = 3.7, moon: Pt3 = [r * Math.cos(this.orbit), r * Math.sin(this.orbit), r * Math.sin(this.orbit) * Math.sin(5.1 * Math.PI / 180)];
    this.renderer.render({ cam: this.cam, rotation: this.rotation, time: this.time, orbit: this.orbit, mode: this.mode(), borders: this.settings.originalBorders && !this.overlay,
                           overlay: this.overlay !== null, moon, quality: "high" });
    if (ms - this.lastLabels > 120) { this.placeLabels(); this.lastLabels = ms; }
    this.frame = requestAnimationFrame((t) => this.tick(t));
  }

  private placeLabels(): void {
    this.labelLayer.replaceChildren();
    if (!this.settings.labels) return;
    const b = basis(this.cam), w = this.surface.clientWidth, hh = this.surface.clientHeight, k = hh / (2 * Math.tan(HALF_FOV));
    const placed = layoutLabels(this.labels, (l) => {
      const p = surfacePoint(l.lonLat, this.rotation);
      if (dot(p, sub(b.eye, p)) <= 0.03) return null;                         // on the far side
      const d = sub(p, b.eye), z = dot(d, b.forward);
      if (z <= 0) return null;
      const x = w / 2 + dot(d, b.right) / z * k, y = hh / 2 - dot(d, b.up) / z * k;
      return x < 0 || x > w || y < 0 || y > hh ? null : [x, y];
    }, 110, 22, 30);
    this.labelLayer.append(...placed.map((l) => h("span", { class: "map-label", text: l.name, css: { left: `${l.x}px`, top: `${l.y}px` } })));
  }

  // ------------------------------------------------------------------------------------------------------------------------------- input
  private at(ev: MouseEvent): LonLat | null {
    const r = this.surface.getBoundingClientRect(), x = ((ev.clientX - r.left) / r.width) * 2 - 1, y = 1 - ((ev.clientY - r.top) / r.height) * 2;
    const b = basis(this.cam);
    const dir = normalise(add(b.forward, add(scaleV(b.right, x * (r.width / r.height) * Math.tan(HALF_FOV)), scaleV(b.up, y * Math.tan(HALF_FOV)))));
    return pickSphere(b.eye, dir, this.rotation);
  }

  private bind(): void {
    const s = this.surface;
    s.addEventListener("pointerdown", (ev) => {
      if (ev.button !== 0) return;
      s.setPointerCapture(ev.pointerId);
      this.pointers.set(ev.pointerId, [ev.clientX, ev.clientY]);
      this.dragStart = [ev.clientX, ev.clientY];
      this.moved = false;
      this.captured = this.pointers.size === 1 && (this.hooks.down?.(this.at(ev), ev) ?? false);
      if (this.captured) { ev.preventDefault(); return; }
      this.focusAt = null;
      if (this.pointers.size === 2) { const p = [...this.pointers.values()] as [[number, number], [number, number]]; this.pinch = Math.hypot(p[0][0] - p[1][0], p[0][1] - p[1][1]); this.moved = true; }
    });
    s.addEventListener("pointermove", (ev) => {
      if (this.captured) { this.hooks.move?.(this.at(ev), ev); return; }
      const prev = this.pointers.get(ev.pointerId);
      if (!prev) { this.hooks.hover?.(this.at(ev), ev); return; }
      this.pointers.set(ev.pointerId, [ev.clientX, ev.clientY]);
      if (this.locked) return;
      if (this.pointers.size === 2) {
        const p = [...this.pointers.values()] as [[number, number], [number, number]], d = Math.hypot(p[0][0] - p[1][0], p[0][1] - p[1][1]);
        if (d > 0) this.target.distance = clamp(this.target.distance * this.pinch / d, 1.06, 40);
        this.pinch = d;
        this.moved = true;
      } else {
        this.target.yaw -= (ev.clientX - prev[0]) * 0.006;
        this.target.pitch = clamp(this.target.pitch + (ev.clientY - prev[1]) * 0.006, -1.52, 1.52);
        if (this.dragStart && Math.hypot(ev.clientX - this.dragStart[0], ev.clientY - this.dragStart[1]) > 4) this.moved = true;
      }
      this.hooks.hover?.(null, null);
    });
    s.addEventListener("pointerup", (ev) => {
      const pinched = this.pointers.size > 1;
      this.pointers.delete(ev.pointerId);
      if (this.captured) { this.captured = false; this.hooks.up?.(this.at(ev), ev); return; }
      if (!this.moved && !pinched) this.hooks.click?.(this.at(ev), ev);
    });
    s.addEventListener("pointercancel", (ev) => { this.pointers.delete(ev.pointerId); this.captured = false; this.moved = true; });
    s.addEventListener("pointerleave", () => this.hooks.hover?.(null, null));
    s.addEventListener("wheel", (ev) => { ev.preventDefault(); this.target.distance = clamp(this.target.distance * Math.exp(clamp(ev.deltaY, -100, 100) * 0.0018), 1.06, 40); }, { passive: false });
    s.addEventListener("dblclick", (ev) => this.hooks.doubleClick?.(this.at(ev), ev));
    s.addEventListener("keydown", (ev) => {
      if (this.locked) return;
      const k = ev.key;
      if (!["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "+", "=", "-"].includes(k)) return;
      ev.preventDefault();
      this.focusAt = null;
      if (k === "ArrowLeft") this.target.yaw -= 0.12;
      if (k === "ArrowRight") this.target.yaw += 0.12;
      if (k === "ArrowUp") this.target.pitch = clamp(this.target.pitch + 0.1, -1.52, 1.52);
      if (k === "ArrowDown") this.target.pitch = clamp(this.target.pitch - 0.1, -1.52, 1.52);
      if (k === "+" || k === "=") this.zoomBy(1 / 0.85);
      if (k === "-") this.zoomBy(0.85);
    });
    s.addEventListener("webglcontextlost", (ev) => { ev.preventDefault(); cancelAnimationFrame(this.frame); this.frame = 0; this.surface.dispatchEvent(new CustomEvent("slai:globe-lost")); });
  }
}
