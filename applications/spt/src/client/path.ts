/** Motion paths. The object's place on the slide is point 1; dragging it somewhere adds the next point, and each point has
 *  its own travel time. Several objects (a group, or a selection) share one route and travel it at the same time.
 *  Every change is saved at once, so Undo takes back one step. */
import { h, replace, s } from "./kit.js";
import { closeModeBar, localPoint, modeBar, modeButton, pixel, takeOver } from "./mode.js";
import type { Bounds, Command } from "./scene.js";
import { clearHits, outline, union } from "./snap.js";
import type { Editor, Item, Track } from "./types.js";

/** Offset from the object's position, in points, and the seconds taken to get there from the point before. */
export interface Point { x: number; y: number; duration: number; easing: string; wait: number; turn?: number; handles?:number[]; curve?:number[]; sharp?:boolean }
export interface Options { constant?:boolean; reverse?:boolean; trigger: string; delay: number; shape: string; orient: string; face: number; back: boolean; repeat: number }
interface State { slide: string; id: string; ids: string[]; points: Point[]; options: Options; sending: number }
interface Drag { pointer: number; index: number; start: { x: number; y: number }; from: Point; moved: boolean; control?:number; sketch?:boolean; before?: Point[] }

const MOST = 50;
const round = (value: number, places = 2) => Number(value.toFixed(places));
const $ = <T extends HTMLElement = HTMLElement>(id: string): T => document.getElementById(id) as unknown as T;

export const EASINGS: [string, string][] = [
  ["linear", "Even speed"], ["ease-in", "Slow start"], ["ease-out", "Slow end"], ["ease-in-out", "Slow start and end"],
  ["sine","Sine"],["quadratic","Quadratic"],["cubic","Cubic"],["quartic","Quartic"],["quintic","Quintic"],
  ["exponential","Exponential"],["circular","Circular"],["step","Step"],["custom","Custom cubic Bézier"],
  ["back-out", "Overshoot, then settle"], ["back-in", "Wind up first"], ["bounce-out", "Bounce at the end"], ["elastic-out", "Spring at the end"],
];
const DEFAULTS: Options = { trigger: "on-click", delay: 0, shape: "straight", orient: "keep", face: 0, back: false, repeat: 1 };

/** The legs in the order they are travelled (as `_legs` in spt_motion.py), with when each starts and arrives, in seconds into one run. */
export function legsOf(points: Point[], options: Pick<Options, "back" | "reverse">): { index: number; back: boolean; start: number; end: number }[] {
  let list = points.map((p, index) => ({ index, back: false, seconds: p.duration, wait: p.wait || 0 }));
  if (options.back) list = list.concat(points.map((p, index) => ({ index, back: true, seconds: p.duration, wait: 0 })).reverse());
  if (options.reverse) list = list.reverse().map((l) => ({ ...l, back: !l.back }));
  let now = 0;
  return list.map((l) => { const start = now; now += l.seconds; const end = now; now += l.wait; return { index: l.index, back: l.back, start, end }; });
}

/** The path an object already has, as points. */
export function pointsOf(tracks: Track[], id: string, canvas: { width: number; height: number }): { points: Point[]; options: Options } {
  const mine = tracks.filter((t) => t.target_id === id && t.effect === "path");
  const x = mine.find((t) => t.property === "path_x"), y = mine.find((t) => t.property === "path_y");
  const base = { ...DEFAULTS, trigger: x?.trigger ?? "on-click", delay: x?.delay ?? 0, repeat: x?.repeat ?? 1 };
  if (x?.motion) {
    const { points, shape, orient, face, back, repeat, constant, reverse } = x.motion;
    return { points: points.map((p) => ({ ...p })), options: { ...base, shape, orient, face, back, repeat, constant:!!constant,reverse:!!reverse } };
  }
  if (!x?.keyframes || !y?.keyframes) return { points: [], options: base };
  const easing = x.easing ?? "ease-in-out";   // older paths: one easing for every leg
  const points = x.keyframes.slice(1).map((frame, i) => ({
    x: round(Number(frame.value) * canvas.width, 3), y: round(Number(y.keyframes![i + 1]!.value) * canvas.height, 3),
    duration: round((frame.offset - x.keyframes![i]!.offset) * (x.duration ?? 1)), easing, wait: 0,
  }));
  return { points, options: base };
}

/* The route between the points, drawn with the same maths the server samples it with (spt_motion.py). */
type Pt = { x: number; y: number; handles?:number[]; sharp?:boolean };
function controls(a:Pt,b:Pt) {
  const x=b.x-a.x,y=b.y-a.y;
  return b.handles || [a.x+x/3-y/4,a.y+y/3+x/4,a.x+2*x/3-y/4,a.y+2*y/3+x/4];
}
function along(shape: string, nodes: Pt[], leg: number, t: number): Pt {
  const p1 = nodes[leg]!, p2 = nodes[leg + 1]!;
  if (shape === "straight") return { x: p1.x + (p2.x - p1.x) * t, y: p1.y + (p2.y - p1.y) * t };
  const p0 = nodes[Math.max(leg - 1, 0)]!, p3 = nodes[Math.min(leg + 2, nodes.length - 1)]!;
  if (shape==="ellipse" || shape==="circle") {
    const u=(1-Math.cos(Math.PI*t))/2, v=Math.sin(Math.PI*t)*(shape==="circle"?1:.55)/2;
    const dx=p2.x-p1.x,dy=p2.y-p1.y;
    return {x:p1.x+dx*u-dy*v,y:p1.y+dy*u+dx*v};
  }
  if (shape!=="curve") {
    const handles=controls(p1,p2),m=1-t;
    const axis=(k:"x"|"y",i:number)=>{
      let q=handles[i]!,r=handles[i+2]!;
      if(shape==="quadratic")return m*m*p1[k]+2*m*t*q+t*t*p2[k];
      if(shape==="smooth"||shape==="freehand") {
        const d=(a:Pt,b:Pt)=>Math.max(1e-6,Math.sqrt(Math.hypot(a.x-b.x,a.y-b.y)));
        const a=d(p0,p1), b=d(p1,p2), c=d(p2,p3);
        const tangent=(x:Pt,y:Pt,z:Pt,l:number,r:number)=>b*((y[k]-x[k])/l-(z[k]-x[k])/(l+r)+(z[k]-y[k])/r)/3;
        q=p1[k]+(p1.sharp?0:tangent(p0,p1,p2,a,b));
        r=p2[k]-(p2.sharp?0:tangent(p1,p2,p3,b,c));
      }
      return m**3*p1[k]+3*m*m*t*q+3*m*t*t*r+t**3*p2[k];
    };
    return {x:axis("x",0),y:axis("y",1)};
  }
  const f = (a: number, b: number, c: number, d: number) => 0.5 * (2 * b + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (-a + 3 * b - 3 * c + d) * t ** 3);
  return { x: f(p0.x, p1.x, p2.x, p3.x), y: f(p0.y, p1.y, p2.y, p3.y) };
}
/** The route as a list of points, and which leg each belongs to. */
function route(shape: string, points: Point[]): { at: Pt; leg: number }[] {
  const nodes: Pt[] = [{ x: 0, y: 0 }, ...points];
  const steps = shape === "straight" ? 1 : 40, out: { at: Pt; leg: number }[] = [{ at: nodes[0]!, leg: 0 }];
  for (let leg = 0; leg < points.length; leg++) for (let k = 1; k <= steps; k++) out.push({ at: along(shape, nodes, leg, k / steps), leg });
  return out;
}
/** The angle the object has on arrival at each point, as the options turn it. */
function anglesOf(points: Point[], options: Options): number[] {
  const out = [0];
  if (options.orient === "set") {
    for (const p of points) out.push(p.turn ?? out[out.length - 1]!);
  } else if (options.orient === "follow") {
    const nodes: Pt[] = [{ x: 0, y: 0 }, ...points];
    let cur = 0;
    points.forEach((_, i) => {
      const before = along(options.shape, nodes, i, 0.97), end = along(options.shape, nodes, i, 1);
      const heading = (Math.atan2(end.y - before.y, end.x - before.x) * 180) / Math.PI + options.face;
      if (end.x !== before.x || end.y !== before.y) cur += ((((heading - cur + 180) % 360) + 360) % 360) - 180;
      out.push(cur);
    });
  } else points.forEach(() => out.push(0));
  return out;
}

export function motionPath(editor: Editor, hooks: { preview(): void; stopPreview(): void; showPanel(open: boolean): void; }) {
  const surface = editor.surface;
  let state: State | null = null;
  let drag: Drag | null = null;
  let layer: SVGGElement | null = null;
  let focus = -1;   // the point whose seconds field gets the cursor when the list is next drawn

  const commandOf = (id: string) => editor.model.scene.commands.find((c) => c.id === id);

  /** The selected objects, if every one of them can be given a path. */
  function target(): Item[] | null {
    const objects = editor.chosen();
    return objects.length && objects.every((o) => !o.locked && !o.parent_id && commandOf(o.id)) ? objects : null;
  }

  function discard(): void {
    state = drag = null;
    layer?.remove();
    layer = null;
    closeModeBar();
    hooks.showPanel(false);
  }
  function close(): void {
    if (!state) return;
    hooks.stopPreview();
    discard();
    editor.redraw();
  }

  /** The frame round everything that travels, where it sits now. */
  const frameOf = (ids: string[]): Bounds => union(ids.map((id) => outline(commandOf(id)!)));

  /** The dashed route and a numbered, see-through copy of what travels at every point. */
  function drawRoute(): void {
    layer?.remove();
    layer = null;
    const nodes = state?.ids.map((id) => surface.querySelector<SVGGElement>(`[data-object="${CSS.escape(id)}"]`));
    if (!state || !nodes || nodes.some((n) => !n) || state.ids.some((id) => !commandOf(id))) return;
    const unit = pixel(surface), box = frameOf(state.ids), centre = { x: box.x + box.width / 2, y: box.y + box.height / 2 };
    const badge = (x: number, y: number, label: number) => [
      s("circle", { class: "path-badge", attrs: { cx: x, cy: y, r: 12 * unit } }),
      s("text", { class: "path-number", text: String(label), attrs: { x, y, "font-size": 12 * unit } }),
    ];
    const angles = anglesOf(state.points, state.options);
    layer = s("g", { class: "path-layer" });
    const numbers: SVGGElement[] = [];
    state.points.forEach((p, i) => {
      const copies = nodes.map((node, n) => {
        const copy = node!.cloneNode(true) as SVGGElement;
        copy.removeAttribute("data-object");
        copy.removeAttribute("class");
        copy.querySelectorAll(".selection").forEach((n) => n.remove());
        // Where the object is turned on arrival, about its own middle.
        const own = outline(commandOf(state!.ids[n]!)!), angle = angles[i + 1] ?? 0;
        return angle ? s("g", { attrs: { transform: `rotate(${angle} ${own.x + own.width / 2} ${own.y + own.height / 2})` } }, copy) : copy;
      });
      const at = { transform: `translate(${p.x} ${p.y})`, "data-point": i };
      layer!.append(s("g", { class: "path-ghost", attrs: at }, ...copies));
      numbers.push(s("g", { class: "path-number-drag", attrs: at }, ...badge(centre.x, centre.y, i + 2)));
    });
    // The route and its numbers lie over the copies, so it can be followed from number to number.
    const line = s("polyline", { class: "path-line", attrs: { points: route(state.options.shape, state.points).map((r) => `${centre.x + r.at.x},${centre.y + r.at.y}`).join(" ") } });
    // Point 1 sits on the object itself, so it must not be in the way of dragging it.
    const first = s("g", { class: "path-start" }, ...badge(centre.x, centre.y, 1));
    layer.append(line, ...numbers, first);
    const points=state.points, path=state.options.shape;
    points.forEach((p,i)=>{
      const a=points[i-1]||{x:0,y:0};
      const nodes=[{x:0,y:0},...points], mid=along(path,nodes,i,.5), next=along(path,nodes,i,.51);
      const degrees=Math.atan2(next.y-mid.y,next.x-mid.x)*180/Math.PI+(state!.options.reverse?180:0);
      layer!.append(s("path",{attrs:{d:"M-5 -4 L3 0 L-5 4",fill:"none",stroke:"#137be3","stroke-width":2,
        "pointer-events":"none",transform:"translate("+(centre.x+mid.x)+" "+(centre.y+mid.y)+") rotate("+degrees+") scale("+unit+")"}}));
      if(path!=="quadratic" && path!=="cubic") return;
      const coords=controls(a,p);
      for(const j of (path==="cubic"?[0,2]:[0])) {
        const start=j===0?a:p, x=centre.x+coords[j], y=centre.y+coords[j+1];
        layer!.append(s("line",{class:"path-line",attrs:{x1:centre.x+start.x,y1:centre.y+start.y,x2:x,y2:y}}),
          s("circle",{attrs:{cx:x,cy:y,r:6*unit,fill:"#d15b28",stroke:"#fff","data-bezier":j,"data-point":i,cursor:"move"}}));
      }
    });
    surface.append(layer);
  }

  const choice = (list: [string, string][], value: string, run: (value: string) => void, label: string): HTMLSelectElement => {
    const box = h("select", { attrs: { "aria-label": label } }, ...list.map(([v, text]) => new Option(text, v)));
    box.value = value;
    box.onchange = () => run(box.value);
    return box;
  };

  /** Every leg: the seconds to get there, how it moves, how long to wait there and, if asked for, the angle. */
  function drawList(): void {
    if (!state) return;
    const now = state;
    const edit = (i: number, part: Partial<Point>) => change(now.points.map((p, j) => (j === i ? { ...p, ...part } : p)));
    const rows = state.points.map((point, i) => {
      const number = (value: number, label: string, min: number, max: number, step: number, set: (value: number) => void) => {
        const box = h("input", { type: "number", value: String(value), attrs: { min, max, step, "aria-label": label } });
        box.onchange = () => {
          const v = box.valueAsNumber;
          if (!(v >= min && v <= max)) { box.value = String(value); return; }
          set(round(v));
        };
        return box;
      };
      const seconds = number(point.duration, `Seconds to reach point ${i + 2}`, 0.05, 600, 0.05, (v) => edit(i, { duration: v }));
      // Straight after a drop the cursor is here, so Undo must still undo the drop while nothing has been typed.
      seconds.onkeydown = (e) => {
        const key = e.key.toLowerCase();
        if (!(e.ctrlKey || e.metaKey) || !["z", "y"].includes(key) || seconds.value !== String(point.duration)) return;
        e.preventDefault();
        $<HTMLButtonElement>(key === "y" || e.shiftKey ? "redo" : "undo").click();
      };
      const turn = number(point.turn ?? 0, `Angle at point ${i + 2}`, -3600, 3600, 1, (v) => edit(i, { turn: v }));
      const rest = [
        h("label", {}, h("span", { text: "Seconds" }), seconds),
        h("label", {}, h("span", { text: "Wait there (s)" }), number(point.wait, `Seconds to wait at point ${i + 2}`, 0, 600, 0.05, (v) => edit(i, { wait: v }))),
        h("label", {}, h("span", { text: "Movement" }), choice(EASINGS, point.easing, (v) => edit(i, { easing: v }), `Movement to point ${i + 2}`)),
        ...(["smooth","freehand"].includes(now.options.shape)?[h("label",{},h("input",{type:"checkbox",checked:!!point.sharp,
          on:{change:e=>edit(i,{sharp:(e.target as HTMLInputElement).checked})}}),"Sharp corner")]:[]),
        ...(now.options.orient === "set" ? [h("label", {}, h("span", { text: "Angle there (°)" }), turn)] : []),
      ];
      return h("li", {}, h("span", { text: `Point ${i + 1} → ${i + 2}` }), ...rest,
        h("button", { class: "btn small ghost", type: "button", text: "Remove", attrs: { "aria-label": `Remove point ${i + 2}` }, on: { click: () => change(now.points.filter((_, j) => j !== i)) } }));
    });
    // Redrawing must not pull the cursor out of the field the person has moved to.
    const typing = [...$("pathPoints").querySelectorAll("input")].indexOf(document.activeElement as HTMLInputElement);
    replace($("pathPoints"), ...rows);
    $("pathEmpty").hidden = Boolean(rows.length);
    const o = state.options, easings = new Set(state.points.map((p) => p.easing));
    $<HTMLSelectElement>("pathTrigger").value = o.trigger;
    $<HTMLInputElement>("pathDelay").value = String(o.delay);
    $<HTMLSelectElement>("pathShape").value = o.shape;
    $<HTMLSelectElement>("pathOrient").value = o.orient;
    $<HTMLSelectElement>("pathFace").value = String(o.face);
    $("pathFaceRow").hidden = o.orient !== "follow";
    $<HTMLInputElement>("pathRepeat").value = String(o.repeat);
    $<HTMLInputElement>("pathBack").checked = o.back;
    $<HTMLInputElement>("pathConstant").checked=!!o.constant;
    $<HTMLInputElement>("pathReverse").checked=!!o.reverse;
    $("pathSmoothingRow").hidden=o.shape!=="freehand";
    $("pathCustomRow").hidden=!easings.has("custom");
    const curve=state.points.find(p=>p.easing==="custom")?.curve;
    if(curve) $<HTMLInputElement>("pathCustom").value=curve.join(",");
    const every = $<HTMLSelectElement>("pathEasing");
    every.querySelector("[value=mixed]")?.remove();
    if (easings.size > 1) every.append(new Option("Different on some legs", "mixed"));
    every.value = easings.size > 1 ? "mixed" : (easings.values().next().value ?? "ease-in-out");
    const run = state.points.reduce((sum, p) => sum + p.duration + p.wait, 0) * (o.back ? 2 : 1);
    $("pathTotal").textContent = rows.length ? `One run takes ${round(run)} s${o.repeat > 1 ? `, ${o.repeat} runs ${round(run * o.repeat)} s` : ""}.` : "";
    $<HTMLButtonElement>("pathRemove").disabled = !rows.length;
    if (focus >= 0) {
      const input = $("pathPoints").querySelectorAll("input")[focus];
      focus = -1;
      input?.focus();
      input?.select();
    } else if (typing >= 0) $("pathPoints").querySelectorAll("input")[typing]?.focus();
  }

  /** Draw the overlay, if a path is being edited. Called after every redraw of the slide. */
  function paint(): boolean {
    layer?.remove();
    layer = null;
    if (!state) return false;
    if (editor.model.slide.id !== state.slide || editor.selection.size !== state.ids.length || !state.ids.every((id) => editor.selection.has(id) && commandOf(id))) {
      discard();
      return false;
    }
    // While changes are travelling, the points here are newer than the server's.
    if (!state.sending) {
      const current=pointsOf(editor.model.slide.timeline.tracks,state.id,editor.model.scene.canvas);
      if (current.points.length || state.points.length) Object.assign(state,current);
    }
    drawRoute();
    drawList();
    return true;
  }

  function change(points: Point[], options: Partial<Options> = {}): void {
    const now = state;
    if (!now) return;
    now.points = points;
    now.options = { ...now.options, ...options };
    if(!points.length && !editor.model.slide.timeline.tracks.some(t=>t.target_id===now.id && t.effect==="path")) {
      drawList();drawRoute();return;
    }
    now.sending++;
    drawRoute();
    drawList();
    const who = now.ids.length > 1 ? { element_ids: now.ids } : { element_id: now.id };
    const sent = points.map(p=>({...p,...(p.easing==="custom"?{curve:p.curve||$<HTMLInputElement>("pathCustom").value.split(",").map(Number)}:{})}));
    void editor.edit([{ op: "set_motion_path", slide_id: now.slide, ...who, points: sent, ...now.options }])
      .finally(() => { now.sending--; if (!now.sending && state === now) editor.redraw(); });
  }

  async function open(): Promise<void> {
    await editor.edit();
    const objects = target();
    if (!objects) return editor.message("Select one or more unlocked objects to give them a motion path.", true);
    const ids = objects.map((o) => o.id), tracks = editor.model.slide.timeline.tracks;
    // The one that already leads the sequence is the one whose route is shown.
    const lead = tracks.slice().sort((a, b) => (a.order || 0) - (b.order || 0)).find((t) => t.effect === "path" && ids.includes(t.target_id))?.target_id ?? ids[0]!;
    state = { slide: editor.model.slide.id, id: lead, ids, points: [], options: { ...DEFAULTS }, sending: 0 };
    const route = (id: string) => JSON.stringify(pointsOf(tracks, id, editor.model.scene.canvas).points);
    const differ = ids.some((id) => route(id) !== route(lead));
    modeBar(ids.length === 1 ? "Drag the object to where it should go next. Drag a number to adjust that point, or the route to add a point in a leg."
      : `These ${ids.length} objects travel together: drag any of them to where they should go next.` + (differ ? " Changing the route gives all of them this one." : ""),
      modeButton("Preview", () => hooks.preview()), modeButton("Done", close, true));
    hooks.showPanel(true);
    editor.redraw();
    surface.focus({ preventScroll: true });
  }

  /** The place on the route nearest `p` and the leg it is on, if `p` is close enough to count as taking hold of it. */
  function onRoute(p: Pt): { at: Pt; leg: number } | null {
    if (!state?.points.length) return null;
    const box = frameOf(state.ids), centre = { x: box.x + box.width / 2, y: box.y + box.height / 2 };
    const here = { x: p.x - centre.x, y: p.y - centre.y }, samples = route(state.options.shape, state.points);
    let best: { at: Pt; leg: number; d: number } | null = null;
    for (let i = 1; i < samples.length; i++) {
      const a = samples[i - 1]!.at, b = samples[i]!.at, vx = b.x - a.x, vy = b.y - a.y, len = vx * vx + vy * vy;
      const t = len ? Math.max(0, Math.min(1, ((here.x - a.x) * vx + (here.y - a.y) * vy) / len)) : 0;
      const at = { x: a.x + vx * t, y: a.y + vy * t }, d = Math.hypot(here.x - at.x, here.y - at.y);
      if (!best || d < best.d) best = { at, leg: samples[i]!.leg, d };
    }
    return best && best.d <= 8 * pixel(surface) ? best : null;
  }

  takeOver(surface, () => Boolean(state), {
    down(e) {
      hooks.stopPreview();
      const element = e.target as Element, own = state!.ids.map((id) => `[data-object="${CSS.escape(id)}"]`).join(",");
      const handle=element.closest<SVGElement>("[data-bezier]");
      if(handle) {
        const index=Number(handle.dataset.point),from=state!.points[index]!;
        drag={pointer:e.pointerId,index,start:localPoint(surface,e),moved:false,control:Number(handle.dataset.bezier),
          from:{...from,handles:controls(state!.points[index-1]||{x:0,y:0},from)}};
        surface.setPointerCapture(e.pointerId);return;
      }
      const number = element.closest<SVGElement>(".path-number-drag")?.dataset["point"];
      // Where a copy overlaps the object, the object is what is being dragged.
      const onObject = document.elementsFromPoint(e.clientX, e.clientY).some((n) => n.closest(own));
      const copy = onObject ? undefined : element.closest<SVGElement>(".path-ghost")?.dataset["point"];
      if (number === undefined && copy === undefined && !onObject) {
        // Taking hold of the route itself puts a new point in the middle of that leg.
        const mid = onRoute(localPoint(surface, e));
        if (!mid) return editor.message("Drag the object to add a point, or press Done.");
        if (state!.points.length >= MOST) return editor.message(`A path has at most ${MOST} points.`, true);
        const before = state!.points, leg = before[mid.leg]!, half = round(Math.max(0.05, leg.duration / 2));
        const added: Point = { x: round(mid.at.x, 3), y: round(mid.at.y, 3), duration: half, easing: "linear", wait: 0 };
        state!.points = [...before.slice(0, mid.leg), added, { ...leg, duration: round(Math.max(0.05, leg.duration - half)) }, ...before.slice(mid.leg + 1)];
        drag = { pointer: e.pointerId, index: mid.leg, start: localPoint(surface, e), from: added, moved: false, before };
        surface.setPointerCapture(e.pointerId);
        return;
      }
      let index = number === undefined ? -1 : Number(number);
      // A number moves its own point; the object or a copy carried on adds the next one, from where it was picked up.
      let from = state!.points[index];
      if (index < 0) {
        if (state!.points.length >= MOST) return editor.message(`A path has at most ${MOST} points.`, true);
        index = state!.points.length;
        const origin = copy === undefined ? { x: 0, y: 0 } : state!.points[Number(copy)]!;
        from = { x: origin.x, y: origin.y, duration: 1, easing: state!.points[state!.points.length - 1]?.easing ?? "ease-in-out", wait: 0 };
      }
      drag = { pointer: e.pointerId, index, start: localPoint(surface, e), from: from!, moved: false, sketch:state!.options.shape==="freehand" && index===state!.points.length };
      surface.setPointerCapture(e.pointerId);
    },
    move(e) {
      if (!drag || drag.pointer !== e.pointerId || !state) return;
      const p = localPoint(surface, e), dx = p.x - drag.start.x, dy = p.y - drag.start.y;
      if (!drag.moved && Math.hypot(dx, dy) < 3 * pixel(surface)) return;
      drag.moved = true;
      if (drag.control!==undefined) {
        const a=drag.control, h=drag.from.handles!.slice();
        const box=frameOf(state.ids), cx=box.x+box.width/2, cy=box.y+box.height/2;
        const hit=editor.snapping.point({x:cx+h[a]+dx,y:cy+h[a+1]+dy},e.altKey,state.ids);
        h[a]=round(hit.x-cx);h[a+1]=round(hit.y-cy);
        state.points[drag.index]={...drag.from,handles:h};drawRoute();return;
      }
      let x = drag.from.x + dx, y = drag.from.y + dy;
      const resolved=editor.snapping.move(state.ids,x,y,e.altKey);
      x=round(resolved.dx,3);y=round(resolved.dy,3);
      const point = { ...drag.from, x, y };
      if (drag.sketch) {
        const prev=state.points[drag.index-1]||drag.from;
        const distance=Math.hypot(x-prev.x,y-prev.y);
        point.duration=round(Math.max(.05,distance/160),3); point.easing="linear";
        state.points[drag.index]=point;
        if(distance>Number($<HTMLInputElement>("pathSmoothing").value)*pixel(surface) && drag.index<MOST-1) drag.index++;
        drawRoute();return;
      }
      const points = state.points.slice();
      points[drag.index] = point;
      state.points = points;
      drawRoute();

    },
    up(e) {
      if (!drag || drag.pointer !== e.pointerId || !state) return;
      const done = drag;
      drag = null;
      clearHits(surface);
      if (!done.moved) {
        if (done.before) {   // a click on the route adds nothing
          state.points = done.before;
          drawRoute();
          drawList();
        }
        return;
      }
      focus = done.index;
      change(state.points);
    },
    key(e) {
      const mod = e.ctrlKey || e.metaKey, key = e.key.toLowerCase();
      if (mod && ["z", "y", "s"].includes(key)) return;   // Undo, redo and save still work
      if (e.key === "F5" || e.key === "Tab" || (e.target as Element).closest("button") && [" ", "Enter"].includes(e.key)) return;
      e.stopImmediatePropagation();
      if (e.key === "Escape") { e.preventDefault(); close(); }
    },
  });

  function setUp(): void {
    const option = (id: string, part: () => Partial<Options>) => ($(id).onchange = () => change(state?.points ?? [], part()));
    option("pathTrigger", () => ({ trigger: $<HTMLSelectElement>("pathTrigger").value }));
    option("pathDelay", () => ({ delay: Math.max(0, $<HTMLInputElement>("pathDelay").valueAsNumber || 0) }));
    option("pathShape", () => ({ shape: $<HTMLSelectElement>("pathShape").value }));
    option("pathOrient", () => ({ orient: $<HTMLSelectElement>("pathOrient").value }));
    option("pathFace", () => ({ face: Number($<HTMLSelectElement>("pathFace").value) }));
    option("pathRepeat", () => ({ repeat: Math.min(1000, Math.max(1, Math.round($<HTMLInputElement>("pathRepeat").valueAsNumber || 1))) }));
    option("pathReverse",()=>({reverse:$<HTMLInputElement>("pathReverse").checked}));
    option("pathConstant",()=>({constant:$<HTMLInputElement>("pathConstant").checked}));
    $("pathCustom").onchange=()=>{
      const curve=$<HTMLInputElement>("pathCustom").value.split(",").map(Number);
      change((state?.points||[]).map(p=>p.easing==="custom"?{...p,curve}:p));
    };
    option("pathBack", () => ({ back: $<HTMLInputElement>("pathBack").checked }));
    const every = $<HTMLSelectElement>("pathEasing");
    every.replaceChildren(...EASINGS.map(([value, text]) => new Option(text, value)));
    every.onchange = () => {
      if (every.value !== "mixed") change((state?.points ?? []).map((p) => ({ ...p, easing: every.value })));
    };
    $("pathRemove").onclick = () => change([]);
  }

  new ResizeObserver(() => { if (state && !drag) drawRoute(); }).observe(surface);
  return { setUp, open, close, paint, target, isOpen: () => Boolean(state) };
}
