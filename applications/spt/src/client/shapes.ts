/** The shape gallery, a shape's parameters and the handles on the slide. A preset's outline is made by the server (`spt_shapes.py`), so
 *  what is drawn here, in a show, in the offline copy and in the exports is the same outline; this file only chooses, asks and drags. */
import { h, openDialog, promptDialog, s } from "./kit.js";
import { localPoint, pixel } from "./mode.js";
import { outlinePath, place, type Geometry } from "./scene.js";
import type { Editor, Item } from "./types.js";

export interface Param { label: string; default: number; min: number; max: number; step: number; integer: boolean }
export interface Preset { id: string; label: string; category: string; description: string; keywords: string[]; open: boolean; params: Record<string, Param>; thumb: Geometry[] }
export interface Mine { id: string; name: string; aspect: number; geometry: Geometry; contours: Geometry[]; style: Record<string, unknown> }
interface Gallery { categories: string[]; shapes: Preset[]; mine: Mine[] }
export interface Handle { id: string; x: number; y: number; maps: { param: string; axis: "x" | "y"; origin: number; scale: number; min: number; max: number }[] }

const clamp = (v: number, low: number, high: number) => Math.min(high, Math.max(low, v));

/** A small picture of an outline in a 100 × 100 box. Open outlines (lines and symbols) are strokes; closed ones are filled. */
export function thumbnail(parts: Geometry[], open: boolean): SVGSVGElement {
  const svg = s("svg", { attrs: { viewBox: "-6 -6 112 112", width: 44, height: 44, "aria-hidden": "true", focusable: "false" } });
  svg.append(s("path", { attrs: { d: parts.map((g) => outlinePath(g, 100, 100)).join(" "), "fill-rule": "evenodd", class: "shape-thumb",
    fill: open ? "none" : "currentColor", "fill-opacity": open ? 1 : .22, stroke: "currentColor", "stroke-width": 5, "stroke-linejoin": "round", "stroke-linecap": "round" } }));
  return svg;
}

export function shapeTool(editor: Editor, coord: (n: number) => number) {
  let cache: Gallery | null = null, dialog: ReturnType<typeof openDialog> | null = null;
  let layer: SVGGElement | null = null;
  let drag: { handle: Handle; pointer: number; dot: SVGElement; bounds: { width: number; height: number }; values: Record<string, number> } | null = null;
  const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

  async function load(fresh = false): Promise<Gallery> {
    if (!cache || fresh) cache = await editor.api.get<Gallery>("/shapes");
    return cache;
  }
  const chosenShape = (): Item | null => {
    const items = editor.chosen();
    return items.length === 1 && items[0]!.kind === "shape" ? items[0]! : null;
  };

  /* ------------------------------------------------------------------ the gallery */
  async function show(replace = false): Promise<void> {
    if (dialog) return;
    await editor.edit();
    const picked = editor.chosen().filter((i) => i.kind === "shape" && !i.locked);
    if (replace && !picked.length) return editor.message("Choose an unlocked shape to change.", true);
    const gallery = await load(true);
    const search = h("input", { type: "search", class: "shape-search", attrs: { "aria-label": "Search shapes", placeholder: "Search shapes", autocomplete: "off" } }) as HTMLInputElement;
    const body = h("div", { class: "shape-gallery" });
    const choose = async (run: () => Promise<void>) => { dialog?.close(); await run(); };
    const paint = () => {
      const q = search.value.trim().toLowerCase();
      const fits = (p: Preset) => !q || [p.label, p.category, p.description, ...p.keywords].some((t) => t.toLowerCase().includes(q));
      const sections = gallery.categories.map((category) => {
        const found = gallery.shapes.filter((p) => p.category === category && fits(p));
        if (!found.length) return null;
        return h("section", { class: "shape-section" }, h("h3", { text: category }), h("div", { class: "shape-grid", attrs: { role: "list" } },
          ...found.map((p) => h("button", { type: "button", class: "shape-tile", attrs: { role: "listitem", title: p.description, "aria-label": p.label, "data-shape": p.id },
            on: { click: () => void choose(() => (replace ? change(p.id) : insert(p.id))) } }, thumbnail(p.thumb, p.open), h("span", { text: p.label })))));
      });
      const mine = replace ? [] : gallery.mine.filter((m) => !q || m.name.toLowerCase().includes(q));
      if (mine.length) sections.push(h("section", { class: "shape-section" }, h("h3", { text: "My shapes" }), h("div", { class: "shape-grid", attrs: { role: "list" } },
        ...mine.map((m) => h("div", { class: "shape-tile mine", attrs: { role: "listitem" } },
          h("button", { type: "button", class: "shape-pick", attrs: { "aria-label": m.name, "data-mine": m.id }, on: { click: () => void choose(() => insertMine(m)) } },
            thumbnail([m.geometry, ...m.contours], m.geometry.closed === false), h("span", { text: m.name })),
          h("button", { type: "button", class: "shape-forget", attrs: { "aria-label": `Remove ${m.name} from My shapes`, title: "Remove from My shapes" }, text: "×",
            on: { click: async () => { Object.assign(gallery, await editor.api.post<Gallery>("/shapes/delete", { id: m.id })); paint(); } } }))))));
      body.replaceChildren(...(sections.filter(Boolean) as HTMLElement[]), ...(sections.some(Boolean) ? [] : [h("p", { class: "muted", text: "No shape matches that search." })]));
    };
    search.addEventListener("input", paint);
    paint();
    dialog = openDialog({ title: replace ? "Change shape" : "Insert a shape", size: "wide", body: h("div", {}, search, body), noCancel: true, cancelLabel: "Close",
      actions: [{ label: "Close", run: () => null }], focus: () => search });
    void dialog.result.then(() => { dialog = null; });
  }

  async function insert(kind: string, extra: Record<string, unknown> = {}, aspect?: number): Promise<void> {
    const { width, height } = editor.model.scene.canvas, id = crypto.randomUUID();
    const w = coord(width * (aspect && aspect > 1.8 ? .3 : .24)), hh = aspect ? coord(w / aspect) : coord(height * .24);
    const bounds = { x: coord((width - w) / 2), y: coord((height - hh) / 2), width: w, height: hh };
    await editor.edit([{ op: "insert_shape", slide_id: editor.model.slide.id, element_id: id, kind, bounds, ...extra }], {}, [id]);
  }
  const insertMine = (m: Mine) => insert("custom", { outline: { geometry: m.geometry, contours: m.contours }, name: m.name, style: m.style }, m.aspect);
  const change = (kind: string) => editor.edit([{ op: "set_shape_params", element_ids: editor.chosen().filter((i) => i.kind === "shape" && !i.locked).map((i) => i.id), shape: kind }]);

  /* ------------------------------------------------------------------ the shape's parameters, in the object panel */
  let shown = "";
  async function panel(): Promise<void> {
    const item = chosenShape(), box = $("shapeParams");
    const kind = item?.payload.params ? String(item.payload.shape) : "";
    const key = item ? item.id + ":" + kind + ":" + JSON.stringify(item.payload.params ?? {}) + ":" + item.locked : "";
    $("shapeOutline").hidden = !item;
    ($("shapeOutline") as HTMLButtonElement).disabled = !item || item.locked || (item.payload.shape === "custom" && !item.payload.params);
    ($("shapeKeep") as HTMLButtonElement).disabled = !item || !item.payload.geometry;
    ($("shapeChange") as HTMLButtonElement).disabled = !item || item.locked;
    if (key === shown) return;
    shown = key;
    if (!kind || !item) { box.replaceChildren(); box.hidden = true; return; }
    const catalog = await load();
    if (shown !== key) return;
    const preset = catalog.shapes.find((p) => p.id === kind);
    box.hidden = !preset || !Object.keys(preset.params).length;
    box.replaceChildren(...Object.entries(preset?.params ?? {}).map(([name, spec]) => {
      const input = h("input", { type: "number", id: "sp-" + name, attrs: { min: spec.min, max: spec.max, step: spec.step, "aria-label": spec.label, "data-param": name } }) as HTMLInputElement;
      input.value = String(item.payload.params[name]);
      input.disabled = item.locked;
      input.addEventListener("change", () => {
        const v = Number(input.value);
        if (!Number.isFinite(v) || v < spec.min || v > spec.max || (spec.integer && !Number.isInteger(v))) {
          editor.message(`${spec.label} must be ${spec.integer ? "a whole number " : ""}between ${spec.min} and ${spec.max}.`, true);
          input.value = String(item.payload.params[name]);
          return;
        }
        void editor.edit([{ op: "set_shape_params", element_id: item.id, params: { [name]: v } }]);
      });
      return h("label", { class: "field" }, spec.label, input);
    }));
  }
  $("shapeChange").addEventListener("click", () => void show(true));
  $("shapeOutline").addEventListener("click", () => {
    const ids = editor.chosen().filter((i) => i.kind === "shape" && !i.locked).map((i) => i.id);
    if (ids.length) void editor.edit([{ op: "convert_shape_to_outline", element_ids: ids }]).then(() => editor.message("The outline is now yours to edit with Vertices. It no longer has settings."));
  });
  $("shapeKeep").addEventListener("click", async () => {
    const item = chosenShape();
    if (!item) return;
    const name = await promptDialog({ title: "Save as my shape", label: "Name", value: item.name, maxLength: 60, confirmLabel: "Save" });
    if (!name) return;
    await editor.edit();
    cache = await editor.api.post<Gallery>("/shapes/save", { slide: editor.model.slide.id, element_id: item.id, name });
    editor.message(`Saved “${name}”. Find it under My shapes when you insert a shape.`);
  });

  /* ------------------------------------------------------------------ handles on the slide */
  function handles(): void {
    layer?.remove(); layer = null;
    const item = chosenShape(), found = item && !item.locked ? editor.model.shapeHandles?.[item.id] : undefined;
    const c = item && editor.model.scene.commands.find((x) => x.id === item.id);
    if (!item || !found?.length || !c || drag) return;
    const { width, height } = c.bounds;
    layer = s("g", { attrs: { transform: place(c, c.bounds), class: "shape-handles" } });
    editor.surface.append(layer);
    const r = 5.5 * pixel(layer);
    for (const handle of found) layer.append(s("circle", { attrs: { cx: handle.x * width, cy: handle.y * height, r, fill: "#ffd24a", stroke: "#26394a",
      "stroke-width": r / 4, cursor: "pointer", "data-shape-handle": handle.id, tabindex: -1 }, class: "shape-handle" },
      s("title", { text: handle.maps.map((m) => item.payload.params[m.param] !== undefined ? m.param.replace("_", " ") : m.param).join(" and ") })));
  }
  window.addEventListener("pointerdown", (e) => {
    const dot = (e.target as Element).closest?.<SVGElement>("[data-shape-handle]");
    const item = chosenShape(), found = item && editor.model.shapeHandles?.[item.id];
    if (!dot || !layer || !item || !found || e.button !== 0) return;
    e.preventDefault(); e.stopImmediatePropagation();
    const handle = found.find((x) => x.id === dot.getAttribute("data-shape-handle"));
    const c = editor.model.scene.commands.find((x) => x.id === item.id);
    if (!handle || !c) return;
    drag = { handle, pointer: e.pointerId, dot, bounds: c.bounds, values: {} };
    dot.setPointerCapture(e.pointerId);
  }, true);
  window.addEventListener("pointermove", (e) => {
    if (!drag || !layer || e.pointerId !== drag.pointer) return;
    e.stopImmediatePropagation();
    const p = localPoint(layer, e), at = { x: clamp(p.x / drag.bounds.width, 0, 1), y: clamp(p.y / drag.bounds.height, 0, 1) };
    drag.values = {};
    for (const m of drag.handle.maps) drag.values[m.param] = Math.round(clamp(m.origin + m.scale * at[m.axis], m.min, m.max) * 1000) / 1000;
    const used = new Set(drag.handle.maps.map((m) => m.axis));
    // the handle follows the pointer along the directions it controls
    if (used.has("x")) drag.dot.setAttribute("cx", String(at.x * drag.bounds.width));
    if (used.has("y")) drag.dot.setAttribute("cy", String(at.y * drag.bounds.height));
    $("timeHint").textContent = Object.entries(drag.values).map(([k, v]) => `${k.replace("_", " ")} ${v}`).join(", ");
  }, true);
  const release = (e: PointerEvent) => {
    if (!drag || e.pointerId !== drag.pointer) return;
    e.stopImmediatePropagation();
    const item = chosenShape(), values = drag.values;
    drag = null;
    if (item && e.type === "pointerup" && Object.keys(values).length) void editor.edit([{ op: "set_shape_params", element_id: item.id, params: values }]);
    else handles();
  };
  window.addEventListener("pointerup", release, true);
  window.addEventListener("pointercancel", release, true);

  return { show, panel, handles, insert };
}
