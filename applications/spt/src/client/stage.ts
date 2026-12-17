/** The slide itself: pick objects (or drag a box round several), drag to move them, pull a handle to resize them,
 *  right-click for the object menu. A group is picked as one; double-click reaches a single object inside it. */
import type { Clipboard } from "./clipboard.js";
import { openMenu, s } from "./kit.js";
import { localPoint, pixel } from "./mode.js";
import { resizeNode, type Bounds, type Command, type Crop } from "./scene.js";
import { atPoint, outline, union, type Axis } from "./snap.js";
import type { Editor, Item, Op } from "./types.js";

export interface StageOptions {
  copies: Clipboard;
  addEffectTo(): void;
  editText(): void;
  activeScene(): Editor["model"]["scene"];
  /** Stop anything that is animating the slide before it is touched. */
  settle(): void;
  /** Draws the open on-slide tool (cropping, motion path) instead of the handles; false when none is open. */
  overlay(): boolean;
  cropPicture(): void;
  editPath(): void;
  addGuide(axis:Axis, at:number): void;
  /** Take the pointer for a margin line under it. */
  grabLine(e: PointerEvent): boolean;
  grouping: { can(): boolean; canUndo(): boolean; group(): void; ungroup(): void };
}
type Box = Item["bounds"];
interface Move { kind: "move"; pointer: number; start: DOMPoint; id: string; ids: string[]; nodes: [Element, string | null][]; dx: number; dy: number; free: boolean; resolved?: {dx:number;dy:number}; started: boolean; again: boolean }
interface Resize {
  kind: "resize"; pointer: number; start: DOMPoint; id: string; hx: number; hy: number; box: Box; next: Box;
  command: Command; node: SVGGElement; image: boolean; ratio: number;
}
/** Several objects resized together, in proportion, from the corner opposite the one being held. */
interface Scale { kind: "scale"; pointer: number; start: DOMPoint; hx: number; hy: number; box: Box; factor: number; parts: [Command, SVGGElement][] }
/** The object, or all the selected ones, being turned by the round handle above them. */
interface Turn {
  kind: "turn"; pointer: number; centre: { x: number; y: number }; from: number; base: number; delta: number; ids: string[];
  several: boolean; nodes: [SVGElement, string | null][];
}
interface Marquee { kind: "marquee"; pointer: number; start: DOMPoint; kept: string[]; node: SVGRectElement | null; box: Bounds | null }

/** Handle positions: -1/0/1 across and down. */
const HANDLES: [number, number, string][] = [
  [-1, -1, "nwse-resize"], [0, -1, "ns-resize"], [1, -1, "nesw-resize"], [1, 0, "ew-resize"],
  [1, 1, "nwse-resize"], [0, 1, "ns-resize"], [-1, 1, "nesw-resize"], [-1, 0, "ew-resize"],
];
const SMALLEST = 8;
const coord = (value: number) => Number(value.toFixed(3));

export function stage(editor: Editor, options: StageOptions) {
  const surface = editor.surface;
  const natural = new Map<string, number>();
  let drag: Move | Resize | Scale | Turn | Marquee | null = null;
  let readout: SVGGElement | null = null;
  let layer: SVGGElement | null = null;

  const point = (e: MouseEvent) => new DOMPoint(e.clientX, e.clientY).matrixTransform(surface.getScreenCTM()!.inverse());
  const commandOf = (id: string) => options.activeScene().commands.find((c) => c.id === id);
  const nodeOf = (id: string) => surface.querySelector<SVGGElement>(`[data-object="${CSS.escape(id)}"]`);
  const itemOf = (id: string) => editor.model.slide.elements.find((o) => o.id === id);
  /** The object and whatever is grouped with it. */
  function mates(id: string): string[] {
    const group = itemOf(id)?.group;
    return group ? editor.model.slide.elements.filter((o) => o.group === group).map((o) => o.id) : [id];
  }


  /** A picture is resized in its own proportions; its frame then matches it exactly. */
  function ratioOf(command: Command): number {
    const asset = command.kind === "image" && command.payload.fit !== "stretch" && command.payload.fit !== "cover" ? command.payload.asset_id : null;
    if (asset && !natural.has(asset)) {
      const probe = new Image();
      probe.onload = () => { if (probe.naturalHeight) natural.set(asset, probe.naturalWidth / probe.naturalHeight); };
      probe.src = editor.asset("/images/" + asset);
    }
    const crop = command.payload.crop as Crop | undefined;
    const kept = crop ? (1 - crop.left - crop.right) / (1 - crop.top - crop.bottom) : 1;
    const whole = asset ? natural.get(asset) : undefined;
    return whole ? whole * kept : command.bounds.width / Math.max(command.bounds.height, 1e-6);
  }

  /** Where a point inside an object (in its own units) lands on the slide. */
  function place(command: Command, box: Box, x: number, y: number): [number, number] {
    const t = command.transform, a = (t.rotation * Math.PI) / 180;
    const px = x * t.scale_x, py = y * t.scale_y;
    return [box.x + px * Math.cos(a) - py * Math.sin(a), box.y + px * Math.sin(a) + py * Math.cos(a)];
  }

  function resizable(): Item | null {
    const objects = editor.chosen();
    const o = objects.length === 1 ? objects[0]! : null;
    if (!o || o.locked || o.parent_id) return null;
    const t = commandOf(o.id)?.transform;
    return t && !t.skew_x && !t.skew_y ? o : null;
  }

  /** The selected objects as one frame, when there are several. */
  function several(): { commands: Command[]; box: Box; free: boolean } | null {
    const objects = editor.chosen();
    if (objects.length < 2) return null;
    const commands = objects.map((o) => commandOf(o.id)).filter((c): c is Command => Boolean(c));
    if (!commands.length) return null;
    return { commands, box: union(commands.map((c) => outline(c))), free: objects.every((o) => !o.locked && !o.parent_id) };
  }

  function frame(found: { box: Box; free: boolean }, box: Box = found.box): void {
    const matrix = surface.getScreenCTM();
    if (!matrix || !matrix.a) return;
    const unit = 1 / Math.hypot(matrix.a, matrix.b), size = 10 * unit;
    layer = s("g", { class: "handles" }, s("rect", { attrs: { ...box, class: "group-box" } }));
    if (found.free) {
      for (const [hx, hy, cursor] of HANDLES.filter(([x, y]) => x && y)) {
        const x = box.x + ((hx + 1) / 2) * box.width, y = box.y + ((hy + 1) / 2) * box.height;
        const handle = s("rect", { attrs: { x: x - size / 2, y: y - size / 2, width: size, height: size, rx: 2 * unit, "data-handle": `${hx},${hy}`, class: "handle" } });
        handle.style.setProperty("cursor", cursor);
        layer.append(handle);
      }
    }
    if (found.free) layer.append(...turnHandle(box.x + box.width / 2, box.y, unit, { x: 0, y: -1 }, { x: box.x + box.width / 2, y: box.y + box.height }));
    surface.append(layer);
  }

  /** The round handle on a stem beside the middle of an edge, where `x`, `y` is the middle of that edge and `up` points away
   *  from the object. Where that would put it off the slide, it goes on the opposite edge instead. */
  function turnHandle(x: number, y: number, unit: number, up = { x: 0, y: -1 }, opposite?: { x: number; y: number }): SVGElement[] {
    const length = 26 * unit, canvas = editor.model.scene.canvas;
    const inside = (p: { x: number; y: number }) => p.x >= 0 && p.y >= 0 && p.x <= canvas.width && p.y <= canvas.height;
    let from = { x, y }, end = { x: x + up.x * length, y: y + up.y * length };
    if (opposite && !inside(end)) {
      const other = { x: opposite.x - up.x * length, y: opposite.y - up.y * length };
      if (inside(other)) [from, end] = [opposite, other];
    }
    const handle = s("circle", { attrs: { cx: end.x, cy: end.y, r: 6 * unit, class: "handle turn-handle", "data-turn": "1" } });
    return [s("line", { attrs: { x1: from.x, y1: from.y, x2: end.x, y2: end.y, class: "turn-stem" } }), handle];
  }

  /** The eight handles of the selected object (four corners round several), kept the same size on screen whatever the zoom. */
  function handles(box?: Box): void {
    layer?.remove();
    layer = null;
    if (options.overlay()) return;
    const group = several();
    if (group) return frame(group, box);
    const o = resizable();
    const command = o && commandOf(o.id);
    const matrix = surface.getScreenCTM();
    if (!o || !command || !matrix || !matrix.a) return;
    const unit = 1 / Math.hypot(matrix.a, matrix.b);
    const bounds = box ?? command.bounds, size = 10 * unit;
    const small = Math.min(bounds.width, bounds.height) < 36 * unit;
    ratioOf(command);
    layer = s("g", { class: "handles" });
    for (const [hx, hy, cursor] of HANDLES) {
      if (small && !(hx && hy)) continue;
      const [x, y] = place(command, bounds, ((hx + 1) / 2) * bounds.width, ((hy + 1) / 2) * bounds.height);
      const handle = s("rect", { attrs: { x: x - size / 2, y: y - size / 2, width: size, height: size, rx: 2 * unit, "data-handle": `${hx},${hy}`, class: "handle" } });
      handle.style.setProperty("cursor", cursor);
      layer.append(handle);
    }
    // The turn handle is above the middle of the top edge, as the object itself is turned.
    const angle = (command.transform.rotation * Math.PI) / 180, [mx, my] = place(command, bounds, bounds.width / 2, 0);
    const [bx, by] = place(command, bounds, bounds.width / 2, bounds.height);
    layer.append(...turnHandle(mx, my, unit, { x: Math.sin(angle), y: -Math.cos(angle) }, { x: bx, y: by }));
    surface.append(layer);
  }

  /** The new frame while a handle is held. Shift keeps or frees the proportions; Alt ignores the grid and the lines. */
  function stretched(r: Resize, p: DOMPoint, event: PointerEvent): Box {
    const t = r.command.transform, a = (t.rotation * Math.PI) / 180;
    const wx = p.x - r.start.x, wy = p.y - r.start.y;
    const dx = (wx * Math.cos(a) + wy * Math.sin(a)) / t.scale_x, dy = (-wx * Math.sin(a) + wy * Math.cos(a)) / t.scale_y;
    const { x, y, width: w, height: ht } = r.box;
    let width = w + r.hx * dx, height = ht + r.hy * dy;
    const locked = r.image !== event.shiftKey;
    let byWidth = r.hy === 0 || (r.hx !== 0 && Math.abs(width / w - 1) >= Math.abs(height / ht - 1));
    const [ox,oy]=place(r.command,r.box,(r.hx+1)*w/2,(r.hy+1)*ht/2);
    const [ax,ay]=place(r.command,r.box,(1-r.hx)*w/2,(1-r.hy)*ht/2);
    const handle={x:ox+wx,y:oy+wy},anchor={x:ax,y:ay};
    const axis=t.rotation||r.hx&&r.hy?undefined:r.hx?"x":"y";
    const snap=editor.snapping.resolve({box:atPoint(handle),handle,anchor,axis,ids:[r.id],free:event.altKey,resize:!t.rotation});
    const across=(snap.dx*Math.cos(a)+snap.dy*Math.sin(a))/t.scale_x;
    const down=(-snap.dx*Math.sin(a)+snap.dy*Math.cos(a))/t.scale_y;
    if(!locked || (r.hx && (t.rotation?byWidth:snap.hits.some(hit=>hit.axis==="x") &&
      (!r.hy||!snap.hits.some(hit=>hit.axis==="y")||Math.abs(across)<=Math.abs(down))))){
      width+=r.hx*across;
      if(locked)byWidth=true;
    }
    if(!locked||!byWidth||(!t.rotation && r.hy && !snap.hits.some(hit=>hit.axis==="x") && snap.hits.some(hit=>hit.axis==="y"))){
      height+=r.hy*down;
      if(locked)byWidth=false;
    }
    width = Math.max(SMALLEST, width);
    height = Math.max(SMALLEST, height);
    if (locked) {
      if (byWidth) height = width / r.ratio;
      else width = height * r.ratio;
      if (Math.min(width, height) < SMALLEST) {
        const grow = SMALLEST / Math.min(width, height);
        width *= grow;
        height *= grow;
      }
    }
    // The opposite side stays where it is; along an untouched axis the object grows from its middle.
    const left = r.hx < 0 ? w - width : r.hx === 0 ? (w - width) / 2 : 0;
    const top = r.hy < 0 ? ht - height : r.hy === 0 ? (ht - height) / 2 : 0;
    const [nx, ny] = place(r.command, r.box, left, top);
    return { x: coord(nx), y: coord(ny), width: coord(width), height: coord(height) };
  }

  /* ------------------------------------------------------------- several objects resized together */
  const resized = (value: number, factor: number) => Number((value * factor).toFixed(2));
  /** A command as it looks `factor` times the size round `anchor`; text keeps its proportion to its box. */
  function scaled(c: Command, factor: number, anchor: { x: number; y: number }): Command {
    const b = c.bounds;
    const bounds = { x: coord(anchor.x + (b.x - anchor.x) * factor), y: coord(anchor.y + (b.y - anchor.y) * factor), width: coord(b.width * factor), height: coord(b.height * factor) };
    if (c.kind !== "text" || c.style.text_fit) return { ...c, bounds };
    const sized = (part: any) => (typeof part?.style?.font_size === "number" ? { ...part, style: { ...part.style, font_size: resized(part.style.font_size, factor) } } : part);
    const paragraphs = (c.payload.paragraphs || []).map((p: any) => sized({ ...p, runs: (p.runs || []).map(sized) }));
    return { ...c, bounds, payload: { ...c.payload, paragraphs }, style: { ...c.style, font_size: resized(c.style["font_size"] || 16, factor) } };
  }
  const anchorOf = (g: Scale) => ({ x: g.hx > 0 ? g.box.x : g.box.x + g.box.width, y: g.hy > 0 ? g.box.y : g.box.y + g.box.height });

  function scaleTo(g: Scale, p: DOMPoint, event: PointerEvent): void {
    const { box, hx, hy } = g, anchor = anchorOf(g);
    const across = (box.width + hx * (p.x - g.start.x)) / box.width, down = (box.height + hy * (p.y - g.start.y)) / box.height;
    let factor = Math.abs(across - 1) >= Math.abs(down - 1) ? across : down;
    const handle={x:anchor.x+hx*box.width*factor,y:anchor.y+hy*box.height*factor};
    const snap=editor.snapping.resolve({box:atPoint(handle),handle,anchor,resize:true,ids:g.parts.map(([c])=>c.id),free:event.altKey});
    const hit=snap.hits.sort((a,b)=>a.score-b.score)[0];
    if(hit) factor+=hit.axis==="x"?snap.dx/(hx*box.width):snap.dy/(hy*box.height);
    const smallest = Math.min(...g.parts.flatMap(([c]) => [c.bounds.width, c.bounds.height]));
    g.factor = Math.max(factor, Math.min(1, SMALLEST / smallest));
    const shown = g.parts.map(([command, node]) => {
      const next = scaled(command, g.factor, anchor);
      resizeNode(node, next, next.bounds);
      return outline(next);
    });
    const now = union(shown);
    handles(now);

  }

  function scaleOperations(g: Scale): Record<string, unknown>[] {
    const anchor = anchorOf(g);
    return g.parts.map(([command]) => {
      const next = scaled(command, g.factor, anchor), item = itemOf(command.id)!;
      const text = command.kind === "text" && !command.style.text_fit ? { style: { ...item.style, font_size: next.style["font_size"] }, payload: { ...item.payload, paragraphs: next.payload.paragraphs } } : {};
      return { op: "update_element", element_id: command.id, updates: { bounds: next.bounds, ...text } };
    });
  }

  /* The slide is redrawn on the first press, so the browser never reports a double click on an object: count it here. */
  let last = { id: "", time: 0, x: 0, y: 0 };
  function twice(e: PointerEvent, id: string): boolean {
    const again = id === last.id && e.timeStamp - last.time < 500 && Math.hypot(e.clientX - last.x, e.clientY - last.y) < 5;
    last = again ? { id: "", time: 0, x: 0, y: 0 } : { id, time: e.timeStamp, x: e.clientX, y: e.clientY };
    return again;
  }
  /** Step into a group, or open what the object holds. */
  function open(id: string): void {
    const item = itemOf(id);
    if (item?.group && editor.selection.size > 1) {
      editor.select([id]);
      editor.paintSelection();
    } else if (item?.kind === "text" || item?.kind === "shape") options.editText();
    else if (item?.kind === "image") options.cropPicture();
  }

  /* ------------------------------------------------------------------ turning */
  const degrees = (p: { x: number; y: number }, c: { x: number; y: number }) => (Math.atan2(p.y - c.y, p.x - c.x) * 180) / Math.PI;
  const wrap = (angle: number) => ((((angle + 180) % 360) + 360) % 360) - 180;

  function startTurn(e: PointerEvent): void {
    e.preventDefault();
    void editor.edit();
    const found = several(), o = resizable(), commands = found ? found.commands : o && commandOf(o.id) ? [commandOf(o.id)!] : [];
    if (!commands.length || (found && !found.free)) return;
    const box = found ? found.box : null, command = commands[0]!, p = point(e);
    const centre = box ? { x: box.x + box.width / 2, y: box.y + box.height / 2 } : (() => {
      const [x, y] = place(command, command.bounds, command.bounds.width / 2, command.bounds.height / 2);
      return { x, y };
    })();
    drag = {
      kind: "turn", pointer: e.pointerId, centre, from: degrees(p, centre), base: box ? 0 : command.transform.rotation, delta: 0, several: Boolean(box),
      ids: commands.map((c) => c.id),
      nodes: commands.map((c) => nodeOf(c.id)!).filter(Boolean).map((n): [SVGElement, string | null] => [n, n.getAttribute("transform")]),
    };
    surface.setPointerCapture(e.pointerId);
  }

  /** Follow the pointer round the middle. Shift moves in steps of 15°; the upright positions pull a little; Alt is exact. */
  function turnTo(t: Turn, p: DOMPoint, event: PointerEvent): void {
    let delta = wrap(degrees(p, t.centre) - t.from);
    const total = t.base + delta;
    let wanted = total;
    if (event.shiftKey) wanted = Math.round(total / 15) * 15;
    else if (!event.altKey) {
      const near = Math.round(total / 90) * 90;
      if (Math.abs(near - total) < 3) wanted = near;
    }
    delta = Number((wanted - t.base).toFixed(2));
    t.delta = delta;
    const about = `rotate(${delta} ${t.centre.x} ${t.centre.y})`;
    for (const [node, was] of t.nodes) node.setAttribute("transform", `${about} ${was ?? ""}`);
    layer?.setAttribute("transform", about);
    const shown = t.several ? delta : ((t.base + delta) % 360 + 360) % 360;
    showReadout(t.centre, `${Number(shown.toFixed(1))}°`);
  }
  function showReadout(at: { x: number; y: number }, text: string): void {
    readout?.remove();
    const unit = pixel(surface), width = (text.length * 8 + 14) * unit;
    readout = s("g", { class: "margin-readout" },
      s("rect", { attrs: { x: at.x - width / 2, y: at.y - 11 * unit, width, height: 22 * unit, rx: 4 * unit } }),
      s("text", { text, attrs: { x: at.x, y: at.y, "font-size": 13 * unit } }));
    surface.append(readout);
  }
  function endReadout(): void {
    readout?.remove();
    readout = null;
  }

  surface.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || !editor.model) return;
    options.settle();
    if ((e.target as Element).closest("[data-turn]")) return startTurn(e);
    const handle = (e.target as Element).closest<SVGElement>("[data-handle]")?.dataset["handle"];
    const group = handle ? several() : null;
    if (handle && group?.free) {
      e.preventDefault();
      void editor.edit();
      const [hx, hy] = handle.split(",").map(Number) as [number, number];
      drag = { kind: "scale", pointer: e.pointerId, start: point(e), hx, hy, box: group.box, factor: 1, parts: group.commands.map((c) => [c, nodeOf(c.id)!]) };
      surface.setPointerCapture(e.pointerId);
      return;
    }
    const o = handle ? resizable() : null;
    if (handle && o) {
      e.preventDefault();
      void editor.edit();
      const command = commandOf(o.id)!, [hx, hy] = handle.split(",").map(Number) as [number, number];
      drag = {
        kind: "resize", pointer: e.pointerId, start: point(e), id: o.id, hx, hy, box: { ...command.bounds }, next: { ...command.bounds },
        command, node: nodeOf(o.id)!, image: ["image", "sdrw"].includes(command.kind), ratio: ratioOf(command),
      };
      surface.setPointerCapture(e.pointerId);
      return;
    }
    const id = (e.target as Element).closest<SVGElement>("[data-object]")?.dataset["object"];
    const modified = e.shiftKey || e.ctrlKey || e.metaKey;
    void editor.edit(); // before the selection moves on, so a half-typed field goes to the object it was typed for
    surface.focus({ preventScroll: true });
    if (!id) {
      last.id = "";
      if (options.grabLine(e)) return;
      const kept = modified ? [...editor.selection] : [];
      if (!modified) editor.select([]);
      editor.paintSelection();
      drag = { kind: "marquee", pointer: e.pointerId, start: point(e), kept, node: null, box: null };
      surface.setPointerCapture(e.pointerId);
      return;
    }
    const selection = editor.selection;
    if (modified && selection.has(id)) for (const mate of mates(id)) selection.delete(mate);
    else if (modified || !selection.has(id)) {
      if (!modified) selection.clear();
      for (const mate of mates(id)) selection.add(mate);
    }
    editor.paintSelection();
    e.preventDefault();
    const again = !modified && twice(e, id);   // acted on at release, so a quick click-then-drag still drags
    if (!selection.has(id) || editor.chosen().some((item) => item.locked || item.parent_id)) return;
    drag = {
      kind: "move", pointer: e.pointerId, start: point(e), id, ids: [...selection],
      nodes: [...surface.querySelectorAll<SVGElement>("[data-object]")].filter((n) => selection.has(n.dataset["object"]!)).map((n) => [n, n.getAttribute("transform")]),
      dx: 0, dy: 0, free: false, started: false, again,
    };
    surface.setPointerCapture(e.pointerId);
  });
  surface.addEventListener("pointermove", (e) => {
    if (!drag || drag.pointer !== e.pointerId) return;
    const p = point(e);
    if (drag.kind === "marquee") {
      if (!drag.box && Math.hypot(p.x - drag.start.x, p.y - drag.start.y) < 3 * pixel(surface)) return;
      drag.box = { x: Math.min(p.x, drag.start.x), y: Math.min(p.y, drag.start.y), width: Math.abs(p.x - drag.start.x), height: Math.abs(p.y - drag.start.y) };
      drag.node?.remove();
      drag.node = s("rect", { attrs: { ...drag.box, class: "marquee" } });
      surface.append(drag.node);
      return;
    }
    const slideId = editor.model.slide.id, work = drag;
    /** Keep the last valid candidate of this gesture; the same operations are what it commits on release. */
    const keep = (ops: () => Op[], what: string) => editor.draft.put("gesture:" + slideId, () => {
      const list = ops();
      return list.length ? { kind: "gesture" as const, slide: slideId, ops: list, summary: what } : null;
    });
    if (drag.kind === "resize") {
      if (p.x === drag.start.x && p.y === drag.start.y) return;
      drag.next = stretched(drag, p, e);
      resizeNode(drag.node, drag.command, drag.next);
      handles(drag.next);
      keep(() => work.kind === "resize" ? [{ op: "update_element", element_id: work.id, updates: { bounds: work.next } }] : [], "Resizing an object");
      return;
    }
    if (drag.kind === "scale") {
      if (p.x !== drag.start.x || p.y !== drag.start.y) { scaleTo(drag, p, e); keep(() => work.kind === "scale" && Math.abs(work.factor - 1) > 1e-4 ? scaleOperations(work) : [], "Scaling the selection"); }
      return;
    }
    if (drag.kind === "turn") {
      turnTo(drag, p, e);
      keep(() => {
        if (work.kind !== "turn" || Math.abs(work.delta) <= 0.001) return [];
        const pivot = work.several ? { pivot: { x: Number(work.centre.x.toFixed(3)), y: Number(work.centre.y.toFixed(3)) } } : {};
        return [{ op: "rotate_elements", slide_id: slideId, element_ids: work.ids, delta: work.delta, ...pivot }];
      }, "Rotating the selection");
      return;
    }
    drag.dx = p.x - drag.start.x;
    drag.dy = p.y - drag.start.y;
    // A click that wobbles must not move anything.
    if (!drag.started && Math.hypot(drag.dx, drag.dy) < 3 * pixel(surface)) return;
    drag.started = true;
    drag.free = e.altKey;
    const move = editor.snapping.move(drag.ids,drag.dx,drag.dy,drag.free);
    drag.resolved={dx:coord(move.dx),dy:coord(move.dy)};
    const mv = drag;
    keep(() => mv.resolved ? [{ op: "arrange_elements", slide_id: slideId, element_ids: mv.ids, mode: "move", ...mv.resolved }] : [], "Moving " + mv.ids.length + (mv.ids.length === 1 ? " object" : " objects"));
    for (const [n, t] of drag.nodes) n.setAttribute("transform", `translate(${move.dx} ${move.dy}) ${t}`);
    layer?.setAttribute("transform", `translate(${move.dx} ${move.dy})`);

  });
  /** Pick what lies wholly inside the box; a group only if all of it does. */
  function enclose(box: Bounds, kept: string[]): void {
    const inside = new Set(editor.model.scene.commands.filter((c) => {
      const o = outline(c);
      return o.x >= box.x && o.y >= box.y && o.x + o.width <= box.x + box.width && o.y + o.height <= box.y + box.height;
    }).map((c) => c.id));
    editor.select([...kept, ...[...inside].filter((id) => mates(id).every((mate) => inside.has(mate)))]);
  }
  surface.addEventListener("pointerup", (e) => {
    if (!drag || drag.pointer !== e.pointerId) return;
    const done = drag;
    drag = null;
    editor.snapping.clear();
    const slide = editor.model.slide.id;
    const draftKey = "gesture:" + slide, before = editor.model.revision;
    /** The gesture is finished: its draft closes once the edit has landed, and stays if it did not. */
    const commit = (work: Promise<void>) => { void editor.draft.applied(draftKey, before, work); return work; };
    if (done.kind === "marquee") {
      done.node?.remove();
      if (done.box) {
        enclose(done.box, done.kept);
        editor.paintSelection();
      }
      return;
    }
    if (done.kind === "resize") {
      const same = (["x", "y", "width", "height"] as const).every((k) => done.next[k] === done.box[k]);
      if (!same) void commit(editor.edit([{ op: "update_element", element_id: done.id, updates: { bounds: done.next } }])).then(editor.paintSelection);
      else void editor.draft.close(draftKey, "canceled");
      return;
    }
    if (done.kind === "turn") {
      endReadout();
      if (Math.abs(done.delta) > 0.001) {
        const pivot = done.several ? { pivot: { x: Number(done.centre.x.toFixed(3)), y: Number(done.centre.y.toFixed(3)) } } : {};
        void commit(editor.edit([{ op: "rotate_elements", slide_id: slide, element_ids: done.ids, delta: done.delta, ...pivot }])).then(editor.paintSelection);
      } else { editor.paintSelection(); void editor.draft.close(draftKey, "canceled"); }
      return;
    }
    if (done.kind === "scale") {
      if (Math.abs(done.factor - 1) > 1e-4) void commit(editor.edit(scaleOperations(done))).then(editor.paintSelection);
      else void editor.draft.close(draftKey, "canceled");
      return;
    }
    if (!done.started) {
      void editor.draft.close(draftKey, "canceled");
      if (done.again) open(done.id);
      return;
    }
    void commit(editor.edit(() => [{ op: "arrange_elements", slide_id: slide, element_ids: done.ids, mode: "move", ...done.resolved }])).then(editor.paintSelection);
  });
  surface.addEventListener("pointercancel", () => { drag = null; endReadout(); editor.paintSelection(); void editor.draft.close("gesture:" + editor.model.slide.id, "canceled"); });
  surface.addEventListener("contextmenu", (e) => {
    if (!editor.model) return;
    e.preventDefault();
    options.settle();
    const id = (e.target as Element).closest<SVGElement>("[data-object]")?.dataset["object"];
    if (id && !editor.selection.has(id)) {
      void editor.edit();
      editor.select(mates(id));
      editor.paintSelection();
    }
    const { copies } = options, objects = editor.chosen(), none = !objects.length, locked = objects.some((o) => o.locked);
    const clip = editor.model.clipboard, slide = editor.model.slide;
    const arrange = (mode: string) => void editor.edit([{ op: "arrange_elements", slide_id: slide.id, element_ids: [...editor.selection], mode }]);
    const at = e.clientX || e.clientY ? { x: e.clientX, y: e.clientY } : undefined;
    const where = point(e);   // on the slide, for a new text box
    openMenu(surface as unknown as HTMLElement, [
      { label: "Cut", icon: "cut", disabled: none || locked, run: () => void copies.copyObjects(true) },
      { label: "Copy", icon: "copy", disabled: none, run: () => void copies.copyObjects() },
      { label: clip?.kind === "slide" ? "Paste slide after" : "Paste", icon: "paste", disabled: !clip, run: () => void copies.paste() },
      { label: "Duplicate", icon: "duplicate", disabled: none, run: () => void copies.duplicateObjects() },
      "separator",
      { label: "Horizontal guide here", run: () => options.addGuide("y",where.y) },
      { label: "Vertical guide here", run: () => options.addGuide("x",where.x) },
      { label: "Text box", icon: "edit", run: () => void editor.addTextBox({ x: where.x, y: where.y }) },
      { label: "Select all", icon: "grid", disabled: !slide.elements.length, run: () => { editor.select(slide.object_ids); editor.paintSelection(); } },
      ...(objects.length === 1 && ["text", "shape"].includes(objects[0]!.kind) ? [{ label: "Edit text", icon: "edit", disabled: locked, run: options.editText }] : []),
      ...(objects.length === 1 && objects[0]!.kind === "image" ? [{ label: "Crop picture", icon: "edit", disabled: locked, run: options.cropPicture }] : []),
      { label: "Add effect", icon: "play", disabled: none || locked, run: options.addEffectTo },
      { label: "Motion path", icon: "chevron-right", disabled: none || locked, run: options.editPath },
      "separator",
      { label: "Group", icon: "grid", disabled: !options.grouping.can(), run: options.grouping.group },
      { label: "Ungroup", icon: "layout", disabled: !options.grouping.canUndo(), run: options.grouping.ungroup },
      "separator",
      { label: "Bring to front", icon: "chevron-up", disabled: none || locked, run: () => arrange("front") },
      { label: "Send to back", icon: "chevron-down", disabled: none || locked, run: () => arrange("back") },
      "separator",
      {
        label: "Delete", icon: "trash", danger: true, disabled: none || locked,
        run: () => void editor.edit(objects.map((o) => ({ op: "remove_element", element_id: o.id })), {}, []),
      },
    ], { label: "Object menu", ...(at ? { at } : {}) });
  });

  new ResizeObserver(() => { if (editor.model && !drag) handles(); }).observe(surface);
  return { handles, busy: () => Boolean(drag) };
}
