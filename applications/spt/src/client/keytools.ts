/** Working with groups of keys in the Keyframe Timeline: selecting, dragging and stretching them together, copying, reversing,
 *  per-segment easing, stepping between keys, motion presets and the Animation Painter. The rules about what a valid track is
 *  live on the server (`spt_keys.py`); every gesture here is one `edit_keys` (or `paste_keys`, `paint_animation`,
 *  `apply_motion_preset`) operation, so it is one undo step and it either applies completely or not at all. */
import type { Editor, Track, Key, Op } from "./types.js";

const $ = (id: string) => document.getElementById(id) as HTMLInputElement;
const round = (a: number) => Number(a.toFixed(5));
const SEP = "\u0000";

export interface KeyContext {
  tracks(): Track[];
  start(t: Track): number;
  time(): number;
  max(): number;
  seek(time: number, sync?: boolean): Promise<void>;
  rows(): void;
  msg(text: string): void;
  single(): { id: string; name: string } | undefined;
  position(time: number): void;
}

/** What each preset changes, so a person can choose which of its properties to keep. The server holds the motion itself. */
export const PRESETS: Record<string, string[]> = {
  "slide-in-left": ["x"], "slide-in-right": ["x"], "slide-in-top": ["y"], "slide-in-bottom": ["y"],
  "fade-in": ["opacity"], "fade-out": ["opacity"], "pop": ["scale_x", "scale_y"], "pulse": ["scale_x", "scale_y"],
  "shake": ["x"], "swing": ["rotation"], "spin": ["rotation"],
};

interface Copied { property: string; time: number; value: any; easing?: string; curve?: number[] }
/** Kept outside any one slide or presentation, so keys copied here can be pasted on another slide or in another tab. */
let clipboard: Copied[] = [];

export const keyId = (t: Track, index: number): string => t.keyframes?.[index]?.id ?? "#" + index;

export function keyTools(editor: Editor, ctx: KeyContext) {
  const chosen = new Set<string>();
  let anchor: string | undefined;
  const authored = (t: Track) => t.effect === "keyframe";
  const at = (t: Track, k: Key) => ctx.start(t) + k.offset * (t.duration ?? 1);
  const addr = (t: Track, i: number) => t.id + SEP + keyId(t, i);
  const parse = (a: string) => { const [track, key] = a.split(SEP); return { track_id: track!, key_id: key! }; };
  const keyElements = () => Array.from(document.querySelectorAll<HTMLElement>("#timeRows [data-key]"));
  const visible = () => ctx.tracks().filter(authored);

  /* ------------------------------------------------------------------ selection */
  function paint(): void {
    const n = chosen.size;
    $("keyCount").textContent = n ? n + (n === 1 ? " key selected" : " keys selected") : "No keys selected";
    for (const b of ["keyShiftApply", "keyStretchApply", "keyReverse", "keyCopy", "segHold", "segLinear", "segSmooth", "segCustom", "keyClear"]) $(b).disabled = !n;
    $("keyPaste").disabled = !clipboard.length || !ctx.single();
    $("keyReverse").disabled = n < 2;
    for (const el of keyElements()) {
      const on = chosen.has(el.dataset["key"]!);
      el.classList.toggle("selected", on);
      el.setAttribute("aria-pressed", String(on));
    }
  }
  /** Keep only the selected keys that still exist (after an edit, an undo or another slide). */
  function prune(): void {
    const live = new Set(ctx.tracks().filter(authored).flatMap((t) => (t.keyframes ?? []).map((_, i) => addr(t, i))));
    for (const a of [...chosen]) if (!live.has(a)) chosen.delete(a);
    if (anchor && !live.has(anchor)) anchor = undefined;
    paint();
    // the rows are redrawn after every edit; a person working from the keyboard keeps their place
    if (viaKeyboard && anchor && (!document.activeElement || document.activeElement === document.body)) keyElements().find((x) => x.dataset["key"] === anchor)?.focus();
  }
  function select(addresses: string[], mode: "set" | "toggle" | "add" = "set"): void {
    if (mode === "set") chosen.clear();
    for (const a of addresses) { if (mode === "toggle" && chosen.has(a)) chosen.delete(a); else chosen.add(a); }
    anchor = addresses.at(-1) ?? anchor;
    paint();
  }
  function range(from: string, to: string): string[] {
    const order = keyElements().map((e) => e.dataset["key"]!);
    const a = order.indexOf(from), b = order.indexOf(to);
    return a < 0 || b < 0 ? [to] : order.slice(Math.min(a, b), Math.max(a, b) + 1);
  }
  function click(e: { shiftKey: boolean; ctrlKey: boolean; metaKey: boolean }, address: string): void {
    if (e.shiftKey && anchor) select(range(anchor, address), "add");
    else if (e.ctrlKey || e.metaKey) select([address], "toggle");
    else select([address], "set");
  }
  const clear = () => { chosen.clear(); anchor = undefined; paint(); };
  function all(): void {
    const item = ctx.single();
    select(visible().filter((t) => !item || t.target_id === item.id).flatMap((t) => (t.keyframes ?? []).map((_, i) => addr(t, i))));
  }
  const refs = () => [...chosen].map(parse);
  const picked = (): { track: Track; key: Key; index: number }[] => visible().flatMap((track) =>
    (track.keyframes ?? []).map((key, index) => ({ track, key, index })).filter((x) => chosen.has(addr(x.track, x.index))));

  /* ------------------------------------------------------------------ doing things */
  async function run(op: Op): Promise<boolean> {
    try { await editor.edit([op]); return true; }
    catch (e) { ctx.msg(e instanceof Error ? e.message : String(e)); ctx.rows(); return false; }
  }
  const keyOp = (action: string, extra: Record<string, unknown> = {}): Op =>
    ({ op: "edit_keys", slide_id: editor.model.slide.id, action, keys: refs(), linked: $("keySync").checked,
       on_collision: $("keyReplace").checked ? "replace" : "reject", ...extra });
  async function edit(action: string, extra: Record<string, unknown> = {}): Promise<boolean> {
    if (!chosen.size) { ctx.msg("Select one or more keys first."); return false; }
    const before = new Set(visible().flatMap((t) => (t.keyframes ?? []).map((k) => k.id).filter(Boolean)));
    // keys saved before keys had identities are addressed by place; the first edit gives them ids, so carry the selection over
    const legacy = [...chosen].map((a) => parse(a)).filter((r) => r.key_id.startsWith("#")).map((r) => ({ id: r.track_id, index: Number(r.key_id.slice(1)),
      size: ctx.tracks().find((t) => t.id === r.track_id)?.keyframes?.length ?? 0 }));
    const ok = await run(keyOp(action, extra));
    if (ok) for (const l of legacy) {
      const t = ctx.tracks().find((x) => x.id === l.id);
      if (t?.keyframes?.length === l.size) { chosen.delete(t.id + SEP + "#" + l.index); chosen.add(addr(t, l.index)); }
    }
    if (ok && action === "duplicate") {          // the copies are what the person works with next
      const fresh = visible().flatMap((t) => (t.keyframes ?? []).map((k, i) => ({ t, k, i })).filter(({ k }) => k.id && !before.has(k.id)));
      select(fresh.map(({ t, i }) => addr(t, i)));
    } else if (ok) prune();
    return ok;
  }
  const nudge = (seconds: number) => edit("move", { delta: round(seconds) });
  const earliest = () => Math.min(...picked().map((p) => at(p.track, p.key)));

  async function reverse() { await edit("reverse"); }
  async function remove() { await edit("delete"); clear(); }
  async function duplicate() {
    const times = picked().map((p) => at(p.track, p.key));
    const span = Math.max(...times) - Math.min(...times);
    await edit("duplicate", { delta: round(Math.max(.25, span + .25)) });
  }
  function copy(): void {
    const keys = picked();
    if (!keys.length) return ctx.msg("Select keys to copy.");
    const first = Math.min(...keys.map((p) => at(p.track, p.key)));
    clipboard = keys.map(({ track, key }) => ({ property: track.property, time: round(at(track, key) - first), value: structuredClone(key.value),
      ...(key.easing ? { easing: key.easing } : {}), ...(key.curve ? { curve: key.curve } : {}) }));
    ctx.msg("Copied " + clipboard.length + (clipboard.length === 1 ? " key." : " keys.") + " Paste puts them on the selected object at the playhead.");
    paint();
  }
  async function paste(): Promise<void> {
    const item = ctx.single();
    if (!item || !clipboard.length) return ctx.msg("Select one object and copy keys first.");
    const ok = await run({ op: "paste_keys", slide_id: editor.model.slide.id, element_id: item.id, at: round(ctx.time()), items: clipboard,
      placement: $("pastePlacement").value, on_collision: $("keyReplace").checked ? "replace" : "reject" });
    if (ok) ctx.msg("Pasted at " + round(ctx.time()) + " s.");
  }
  async function segment(easing: string): Promise<void> {
    const curve = $("curveCoords").value.split(",").map(Number);
    await edit("easing", { easing, ...(easing === "custom" ? { curve } : {}) });
  }

  /* ------------------------------------------------------------------ time: snapping and stepping */
  const grid = () => Number($("gridSize").value) || 0.25;
  /** `time` pulled to a nearby key, the playhead or the grid, whichever is enabled and closest, within about 8 pixels. */
  function snap(time: number, laneWidth: number, skip: Set<string> = chosen): { time: number; hit: string } {
    const reach = laneWidth > 0 ? 8 / laneWidth * ctx.max() : 0;
    const candidates: { time: number; hit: string }[] = [];
    if ($("snapKeys").checked) for (const t of visible()) (t.keyframes ?? []).forEach((k, i) => { if (!skip.has(addr(t, i))) candidates.push({ time: at(t, k), hit: "key" }); });
    if ($("snapHead").checked) candidates.push({ time: ctx.time(), hit: "playhead" });
    if ($("snapGrid").checked) candidates.push({ time: Math.round(time / grid()) * grid(), hit: "grid" });
    let best = { time, hit: "" }, distance = reach;
    for (const c of candidates) if (Math.abs(c.time - time) <= distance) { distance = Math.abs(c.time - time); best = c; }
    return { time: Math.max(0, round(best.time)), hit: best.hit };
  }
  function times(): number[] {
    const item = ctx.single();
    return [...new Set(visible().filter((t) => !item || t.target_id === item.id).flatMap((t) => (t.keyframes ?? []).map((k) => round(at(t, k)))))].sort((a, b) => a - b);
  }
  function step(direction: 1 | -1): void {
    const now = round(ctx.time()), list = times();
    const next = direction > 0 ? list.find((t) => t > now + 1e-4) : [...list].reverse().find((t) => t < now - 1e-4);
    if (next === undefined) return ctx.msg(direction > 0 ? "No later key." : "No earlier key.");
    void ctx.seek(next, true);
  }

  /* ------------------------------------------------------------------ dragging a group of keys */
  /** Attach selecting and dragging to one key marker. Alt-drag stretches the group's timing around its earliest key. */
  function marker(el: HTMLElement, lane: HTMLElement, track: Track, index: number, pick: (when: number) => void): void {
    const address = addr(track, index);
    el.dataset["key"] = address;
    el.setAttribute("aria-pressed", String(chosen.has(address)));
    el.classList.toggle("selected", chosen.has(address));
    let startX = 0, grabbed = 0, anchorTime = 0, moved = false, mode: "move" | "stretch" = "move", shifts: [HTMLElement, number][] = [];
    el.onpointerdown = (e) => {
      if (e.button !== 0) return;
      moved = false; startX = e.clientX; el.setPointerCapture(e.pointerId);
      if (!chosen.has(address) && !(e.shiftKey || e.ctrlKey || e.metaKey)) select([address]);
      grabbed = at(track, track.keyframes![index]!);
      mode = e.altKey ? "stretch" : "move";
      anchorTime = chosen.has(address) && chosen.size ? earliest() : grabbed;
      shifts = keyElements().filter((x) => chosen.has(x.dataset["key"]!)).map((x) => [x, parseFloat(x.style.left)] as [HTMLElement, number]);
    };
    el.onpointermove = (e) => {
      if (!el.hasPointerCapture(e.pointerId)) return;
      const width = lane.getBoundingClientRect().width;
      if (!moved && Math.abs(e.clientX - startX) < 3) return;
      moved = true;
      const raw = grabbed + (e.clientX - startX) / width * ctx.max();
      const target = snap(raw, width).time;
      if (mode === "move") {
        const delta = target - grabbed, lowest = Math.min(...picked().map((p) => at(p.track, p.key)));
        const bounded = Math.max(delta, -lowest);          // never before 0 s: the server refuses that too
        for (const [x, left] of shifts) x.style.left = left + bounded / ctx.max() * 100 + "%";
        ctx.msg("Move " + (bounded >= 0 ? "+" : "") + round(bounded) + " s" + (snap(raw, width).hit ? " · snaps to " + snap(raw, width).hit : ""));
      } else {
        const factor = grabbed === anchorTime ? 1 : Math.max(.01, (target - anchorTime) / (grabbed - anchorTime));
        for (const [x, left] of shifts) x.style.left = (anchorTime + (left / 100 * ctx.max() - anchorTime) * factor) / ctx.max() * 100 + "%";
        ctx.msg("Stretch ×" + round(factor));
      }
    };
    el.onpointerup = (e) => {
      if (el.hasPointerCapture(e.pointerId)) el.releasePointerCapture(e.pointerId);
      if (!moved) { click(e, address); pick(round(grabbed)); return; }
      const width = lane.getBoundingClientRect().width;
      const target = snap(grabbed + (e.clientX - startX) / width * ctx.max(), width).time;
      if (mode === "move") void edit("move", { delta: round(Math.max(target - grabbed, -Math.min(...picked().map((p) => at(p.track, p.key))))) });
      else void edit("scale", { factor: round(Math.max(.01, (target - anchorTime) / ((grabbed - anchorTime) || 1))), anchor: round(anchorTime) });
      window.setTimeout(() => { moved = false; }, 0);
    };
    el.onpointercancel = () => { moved = false; ctx.rows(); };
    el.onkeydown = (e) => {
      if (e.key === " " || e.key === "Enter") { e.preventDefault(); click(e, address); pick(round(at(track, track.keyframes![index]!))); }
    };
  }

  /** Range selection by dragging a box over the rows. */
  function band(root: HTMLElement): void {
    root.addEventListener("pointerdown", (e) => {
      if ((e.target as HTMLElement).closest("button,summary,input,select") || e.button !== 0) return;
      const origin = { x: e.clientX, y: e.clientY }, box = document.createElement("div");
      box.className = "key-band"; root.append(box);
      const bounds = root.getBoundingClientRect();
      let drawn = false;
      const draw = (x: number, y: number) => {
        const l = Math.min(origin.x, x), t = Math.min(origin.y, y);
        Object.assign(box.style, { left: l - bounds.left + "px", top: t - bounds.top + root.scrollTop + "px", width: Math.abs(x - origin.x) + "px", height: Math.abs(y - origin.y) + "px" });
      };
      const move = (m: PointerEvent) => { if (Math.abs(m.clientX - origin.x) + Math.abs(m.clientY - origin.y) > 4) { drawn = true; draw(m.clientX, m.clientY); } };
      const up = (m: PointerEvent) => {
        root.removeEventListener("pointermove", move); root.removeEventListener("pointerup", up); box.remove();
        if (!drawn) { if (!(m.shiftKey || m.ctrlKey || m.metaKey)) clear(); return; }
        const l = Math.min(origin.x, m.clientX), r = Math.max(origin.x, m.clientX), t = Math.min(origin.y, m.clientY), b = Math.max(origin.y, m.clientY);
        const hit = keyElements().filter((k) => { const q = k.getBoundingClientRect(); return q.right >= l && q.left <= r && q.bottom >= t && q.top <= b; }).map((k) => k.dataset["key"]!);
        select(hit, m.shiftKey || m.ctrlKey || m.metaKey ? "add" : "set");
      };
      root.addEventListener("pointermove", move); root.addEventListener("pointerup", up);
    });
  }

  /* ------------------------------------------------------------------ keyboard */
  let viaKeyboard = false;
  function keyboard(e: KeyboardEvent): void {
    const target = e.target as HTMLElement;
    if (target.closest("input,select,textarea")) return;
    viaKeyboard = true;
    const mod = e.ctrlKey || e.metaKey, k = e.key.toLowerCase();
    if (mod && k === "a") { e.preventDefault(); all(); }
    else if (mod && k === "c") { e.preventDefault(); copy(); }
    else if (mod && k === "v") { e.preventDefault(); void paste(); }
    else if (mod && k === "d") { e.preventDefault(); void duplicate(); }
    else if (k === "escape") { clear(); }
    else if ((k === "delete" || k === "backspace") && chosen.size) { e.preventDefault(); void remove(); }
    else if (k === "arrowleft" || k === "arrowright") {
      e.preventDefault();
      const dir = k === "arrowright" ? 1 : -1;
      if (e.altKey && chosen.size) void nudge(dir * (e.shiftKey ? grid() : .05));
      else moveFocus(dir, e.shiftKey);
    }
  }
  /** Arrow keys walk from key to key along the row; with Shift they extend the selection. */
  function moveFocus(dir: 1 | -1, extend: boolean): void {
    const order = keyElements().sort((a, b) => parseFloat(a.style.left) - parseFloat(b.style.left));
    const rowOf = (el: HTMLElement) => el.closest(".time-track");
    const current = (document.activeElement as HTMLElement)?.dataset?.["key"] ? document.activeElement as HTMLElement : order.find((x) => x.dataset["key"] === anchor);
    const row = current ? rowOf(current) : order[0] ? rowOf(order[0]) : null;
    const line = order.filter((x) => rowOf(x) === row);
    if (!line.length) return;
    const index = current ? line.indexOf(current) : dir > 0 ? -1 : line.length;
    const next = line[Math.max(0, Math.min(line.length - 1, index + dir))]!;
    next.focus();
    if (extend && anchor) select(range(anchor, next.dataset["key"]!), "add"); else select([next.dataset["key"]!]);
    const when = round(Number(parseFloat(next.style.left)) / 100 * ctx.max());
    ctx.position(when);
  }

  /* ------------------------------------------------------------------ track flags, presets and the Painter */
  async function flag(ids: string[], updates: Record<string, unknown>): Promise<void> {
    await run({ op: "update_tracks", slide_id: editor.model.slide.id, track_ids: ids, updates });
  }
  async function preset(): Promise<void> {
    const items = editor.chosen().filter((i) => !i.locked);
    if (!items.length) return ctx.msg("Select the objects to animate.");
    const name = $("presetPick").value;
    const properties = [...document.querySelectorAll<HTMLInputElement>("#presetProps input:checked")].map((c) => c.value);
    if (!properties.length) return ctx.msg("Choose at least one property of the preset.");
    const ok = await run({ op: "apply_motion_preset", slide_id: editor.model.slide.id, element_ids: items.map((i) => i.id), preset: name,
      at: round(ctx.time()), properties, speed: Number($("presetSpeed").value) || 1 });
    if (ok) ctx.msg("Added " + name.replaceAll("-", " ") + " as editable keys at " + round(ctx.time()) + " s.");
  }
  function presetProps(): void {
    const name = $("presetPick").value;
    const box = document.getElementById("presetProps")!;
    box.replaceChildren(...(PRESETS[name] ?? []).map((p) => {
      const label = document.createElement("label"), input = document.createElement("input");
      input.type = "checkbox"; input.value = p; input.checked = true;
      label.append(input, " " + p.replaceAll("_", " "));
      return label;
    }));
  }
  async function paint_(): Promise<void> {
    const items = editor.chosen();
    if (items.length < 2) return ctx.msg("Select the object to copy from first, then Shift-click the objects to paint.");
    const [source, ...targets] = items;
    const ok = await run({ op: "paint_animation", slide_id: editor.model.slide.id, source_id: source!.id, target_ids: targets.filter((t) => !t.locked).map((t) => t.id),
      placement: $("pastePlacement").value === "absolute" ? "absolute" : "relative" });
    if (ok) ctx.msg("Painted the keys of “" + source!.name + "” onto " + targets.length + (targets.length === 1 ? " object." : " objects."));
  }

  /* ------------------------------------------------------------------ wiring */
  const press = (id: string, fn: () => unknown) => { $(id).onclick = () => void fn(); };
  press("keySelectAll", all); press("keyClear", clear);
  press("keyShiftApply", () => nudge(Number($("keyShift").value) || 0));
  press("keyStretchApply", () => { const f = Number($("keyStretch").value); return f > 0 ? edit("scale", { factor: f, anchor: round(earliest()) }) : ctx.msg("Enter a stretch factor above 0."); });
  press("keyReverse", reverse); press("keyCopy", copy); press("keyPaste", paste);
  press("segHold", () => segment("step")); press("segLinear", () => segment("linear")); press("segSmooth", () => segment("ease")); press("segCustom", () => segment("custom"));
  press("keyPrev", () => step(-1)); press("keyNext", () => step(1));
  press("loopSel", () => { const t = picked().map((p) => at(p.track, p.key)); if (t.length < 2) return ctx.msg("Select at least two keys to loop between them.");
    $("loopIn").value = String(round(Math.min(...t))); $("loopOut").value = String(round(Math.max(...t))); $("loopOn").checked = true; });
  press("presetApply", preset); press("painter", paint_);
  $("presetPick").onchange = presetProps; presetProps();
  $("timeFilter").oninput = () => ctx.rows();
  for (const id of ["snapKeys", "snapHead", "snapGrid"]) $(id).onchange = () => ctx.msg("Snapping: " + ["snapKeys", "snapHead", "snapGrid"].filter((x) => $(x).checked).map((x) => ({ snapKeys: "keys", snapHead: "playhead", snapGrid: "grid" } as Record<string, string>)[x]).join(", ") + ".");
  const rows = document.getElementById("timeRows")!;
  rows.tabIndex = 0;
  rows.setAttribute("aria-label", "Keyframe rows. Arrow keys move between keys, Shift extends the selection, Alt with arrows shifts selected keys, Delete removes them.");
  rows.addEventListener("keydown", keyboard);
  rows.addEventListener("pointerdown", () => { viaKeyboard = false; });
  band(rows);
  paint();

  const moveTo = (time: number) => edit("move", { delta: round(time - earliest()) });
  return { marker, prune, paint, flag, step, remove, duplicate, moveTo, selected: () => chosen.size, loop: () => $("loopOn").checked ? { from: Number($("loopIn").value) || 0, to: Number($("loopOut").value) || 0 } : null };
}
