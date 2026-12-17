/** Cropping a picture on the slide: the whole picture shows faintly, the kept part has handles. Done cuts it there;
 *  nothing is thrown away, so the picture can be widened again at any time. */
import { s } from "./kit.js";
import { closeModeBar, localPoint, modeBar, modeButton, pixel, takeOver } from "./mode.js";
import { place, shownBox, type Command, type Crop } from "./scene.js";
import type { Editor, Item } from "./types.js";

interface Rect { x: number; y: number; width: number; height: number }
interface State { slide: string; id: string; key: string; command: Command; aspect: number; full: Rect; win: Rect }
interface Drag { pointer: number; hx: number; hy: number; start: { x: number; y: number }; win: Rect }

const HANDLES = [[-1, -1], [0, -1], [1, -1], [1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0]] as const;
const round = (value: number, places = 3) => Number(value.toFixed(places));
const clamp = (value: number, low: number, high: number) => Math.min(Math.max(value, low), high);

export function cropping(editor: Editor) {
  const surface = editor.surface;
  let state: State | null = null;
  let drag: Drag | null = null;
  let layer: SVGGElement | null = null;

  const commandOf = (id: string) => editor.model.scene.commands.find((c) => c.id === id);
  const keyOf = (c: Command) => JSON.stringify([c.bounds, c.payload.crop, c.payload.fit, c.payload.asset_id, c.transform]);

  /** The single picture that is selected and may be cropped, if there is one. */
  function target(): Item | null {
    const objects = editor.chosen();
    const o = objects.length === 1 ? objects[0]! : null;
    if (!o || o.kind !== "image" || o.locked || o.parent_id) return null;
    const t = commandOf(o.id)?.transform;
    return t && !t.skew_x && !t.skew_y && t.scale_x > 0 && t.scale_y > 0 ? o : null;
  }

  function discard(): void {
    state = drag = null;
    layer?.remove();
    layer = null;
    closeModeBar();
  }
  function close(): void {
    if (!state) return;
    discard();
    editor.redraw();
  }

  /** Draw the overlay, if cropping is open. Called after every redraw of the slide. */
  function paint(): boolean {
    layer?.remove();
    layer = null;
    if (!state) return false;
    const command = commandOf(state.id);
    if (!command || editor.model.slide.id !== state.slide || editor.selection.size !== 1 || !editor.selection.has(state.id) || keyOf(command) !== state.key) {
      discard();
      return false;
    }
    surface.querySelector(`[data-object="${CSS.escape(state.id)}"]`)?.setAttribute("visibility", "hidden");
    const { full, win } = state;
    const picture = () => s("image", { attrs: { x: full.x, y: full.y, width: full.width, height: full.height, preserveAspectRatio: "none", href: editor.asset("/images/" + command.payload.asset_id) } });
    layer = s("g", { class: "crop-layer", attrs: { transform: place(command, command.bounds) } });
    const faint = picture();
    faint.setAttribute("opacity", ".3");
    layer.append(faint,
      s("svg", { attrs: { ...win, viewBox: `${win.x} ${win.y} ${win.width} ${win.height}`, preserveAspectRatio: "none", overflow: "hidden" } }, picture()),
      s("rect", { class: "crop-window", attrs: { ...win, "data-crop": "0,0" } }));
    surface.append(layer);
    const size = 11 * pixel(layer);
    for (const [hx, hy] of HANDLES) {
      const x = win.x + ((hx + 1) / 2) * win.width, y = win.y + ((hy + 1) / 2) * win.height;
      const handle = s("rect", { class: "crop-handle", attrs: { x: x - size / 2, y: y - size / 2, width: size, height: size, "data-crop": `${hx},${hy}` } });
      handle.style.setProperty("cursor", !hx ? "ns-resize" : !hy ? "ew-resize" : hx === hy ? "nwse-resize" : "nesw-resize");
      layer.append(handle);
    }
    return true;
  }

  async function open(): Promise<void> {
    await editor.edit();
    const o = target();
    if (!o) return editor.message("Select one unlocked picture to crop it.", true);
    const command = commandOf(o.id)!;
    const probe = new Image();
    probe.src = editor.asset("/images/" + command.payload.asset_id);
    try {
      await probe.decode();
    } catch {
      return editor.message("This picture could not be loaded.", true);
    }
    const aspect = round(probe.naturalWidth / probe.naturalHeight, 6);
    const crop: Crop = { left: 0, top: 0, right: 0, bottom: 0, ...(command.payload.crop as Crop | undefined), aspect };
    const { width, height } = command.bounds;
    const kept = shownBox(crop, (command.payload.fit as string) || "contain", width, height);
    const across = 1 - crop.left - crop.right, down = 1 - crop.top - crop.bottom;
    const full = { x: kept.x - (crop.left * kept.width) / across, y: kept.y - (crop.top * kept.height) / down, width: kept.width / across, height: kept.height / down };
    // What shows now: a picture that overflows its frame ("cover") is cut at the frame.
    const left = Math.max(0, kept.x), top = Math.max(0, kept.y);
    const win = { x: left, y: top, width: Math.min(width, kept.x + kept.width) - left, height: Math.min(height, kept.y + kept.height) - top };
    state = { slide: editor.model.slide.id, id: o.id, key: keyOf(command), command, aspect, full, win };
    modeBar("Drag a black handle to cut the picture; drag inside to move the cut.",
      modeButton("Show whole picture", () => { if (state) { state.win = { ...state.full }; paint(); } }),
      modeButton("Cancel", close), modeButton("Done", () => void finish(), true));
    editor.redraw();
    surface.focus({ preventScroll: true });
  }

  /** Apply the cut as one step. The frame then fits the part that is kept. */
  async function finish(): Promise<void> {
    if (!state) return;
    const { id, command, full, win, aspect } = state;
    const o = editor.model.slide.elements.find((item) => item.id === id);
    const share = (value: number) => round(clamp(value, 0, 0.99), 6);
    const crop = {
      left: share((win.x - full.x) / full.width), top: share((win.y - full.y) / full.height),
      right: share((full.x + full.width - win.x - win.width) / full.width),
      bottom: share((full.y + full.height - win.y - win.height) / full.height), aspect,
    };
    const t = command.transform, a = (t.rotation * Math.PI) / 180, px = win.x * t.scale_x, py = win.y * t.scale_y;
    const bounds = {
      x: round(command.bounds.x + px * Math.cos(a) - py * Math.sin(a)), y: round(command.bounds.y + px * Math.sin(a) + py * Math.cos(a)),
      width: round(win.width), height: round(win.height),
    };
    discard();
    if (!o) return editor.redraw();
    const payload = { ...o.payload };
    if (crop.left || crop.top || crop.right || crop.bottom) payload.crop = crop;
    else delete payload.crop;
    const same = JSON.stringify(payload.crop) === JSON.stringify(o.payload.crop) && (["x", "y", "width", "height"] as const).every((k) => bounds[k] === round(command.bounds[k]));
    if (same) return editor.redraw();
    editor.redraw();
    await editor.edit([{ op: "update_element", element_id: id, updates: { payload, bounds } }]);
  }

  takeOver(surface, () => Boolean(state), {
    down(e) {
      const handle = (e.target as Element).closest<SVGElement>("[data-crop]")?.dataset["crop"];
      if (!handle || !layer) return void finish();   // a click away from the picture keeps the cut
      const [hx, hy] = handle.split(",").map(Number) as [number, number];
      drag = { pointer: e.pointerId, hx, hy, start: localPoint(layer, e), win: { ...state!.win } };
      surface.setPointerCapture(e.pointerId);
    },
    move(e) {
      if (!drag || drag.pointer !== e.pointerId || !state || !layer) return;
      const p = localPoint(layer, e), dx = p.x - drag.start.x, dy = p.y - drag.start.y;
      const { win, hx, hy } = drag, full = state.full;
      const least = (size: number) => Math.max(Math.min(8, size), size * 0.01);
      if (!hx && !hy) {
        state.win = { ...win, x: clamp(win.x + dx, full.x, full.x + full.width - win.width), y: clamp(win.y + dy, full.y, full.y + full.height - win.height) };
      } else {
        let left = win.x, top = win.y, right = win.x + win.width, bottom = win.y + win.height;
        if (hx < 0) left = clamp(left + dx, full.x, right - least(full.width));
        if (hx > 0) right = clamp(right + dx, left + least(full.width), full.x + full.width);
        if (hy < 0) top = clamp(top + dy, full.y, bottom - least(full.height));
        if (hy > 0) bottom = clamp(bottom + dy, top + least(full.height), full.y + full.height);
        state.win = { x: left, y: top, width: right - left, height: bottom - top };
      }
      paint();
    },
    up(e) { if (drag?.pointer === e.pointerId) drag = null; },
    key(e) {
      e.stopImmediatePropagation();
      if (e.key === "Escape") { e.preventDefault(); close(); }
      else if (e.key === "Enter" && !(e.target as Element).closest("button")) { e.preventDefault(); void finish(); }
    },
  });

  new ResizeObserver(() => { if (state) paint(); }).observe(surface);
  return { open, close, finish, paint, target, isOpen: () => Boolean(state) };
}
