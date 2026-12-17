/** The Style section of the inspector: gradients and patterns, stroke details, shadow, glow, reflection and blur, picture
 *  adjustments, masks and blend. Every control sends an ordinary `update_element` for the chosen objects, so each change is one
 *  undoable revision. What the keys mean, and their ranges, are defined by `spt_paint.py`; the server checks every value again. */
import { h } from "./kit.js";
import type { Editor, Item, Op } from "./types.js";

type Paint = { type: string; angle?: number; cx?: number; cy?: number; r?: number; stops?: { id: string; offset: number; color: string; opacity?: number }[];
  pattern?: string; fore?: string; back?: string; size?: number };
const HEX = /^#[0-9a-f]{6}/i;
const hexOf = (value: unknown, fallback: string): string => (typeof value === "string" && HEX.test(value) ? value.slice(0, 7) : fallback);
const num = (value: unknown, fallback: number): number => (typeof value === "number" && Number.isFinite(value) ? value : fallback);
const clamp = (v: number, low: number, high: number) => Math.min(high, Math.max(low, v));

/** A colour a little lighter or darker: the second stop of a new gradient. */
export function shade(color: string, amount: number): string {
  const part = (i: number) => clamp(Math.round(parseInt(color.slice(i, i + 2), 16) + 255 * amount), 0, 255).toString(16).padStart(2, "0");
  return "#" + part(1) + part(3) + part(5);
}
const mixHex = (a: string, b: string): string => "#" + [1, 3, 5].map((i) => Math.round((parseInt(a.slice(i, i + 2), 16) + parseInt(b.slice(i, i + 2), 16)) / 2).toString(16).padStart(2, "0")).join("");

export const DEFAULTS = {
  shadow: { x: 0, y: 4, blur: 8, color: "#000000", opacity: 0.35, inset: false },
  glow: { radius: 8, color: "#ffd24a", opacity: 0.6 },
  reflection: { opacity: 0.35, gap: 2, size: 0.5 },
  blur: { radius: 4 },
} as const;

/** The paint a person gets when they choose a kind: built from the colour they have, so nothing jumps. */
export function newPaint(kind: string, base: string, previous?: Paint): Paint {
  if (kind === "pattern") return { type: "pattern", pattern: "stripes", fore: shade(base, -0.25), back: base, size: 12, angle: 45 };
  const stops = previous?.stops?.length ? previous.stops : [{ id: "s1", offset: 0, color: base }, { id: "s2", offset: 1, color: shade(base, -0.3) }];
  return kind === "radial" ? { type: "radial", cx: 0.5, cy: 0.5, r: 0.5, stops } : { type: "linear", angle: 90, stops };
}

export function stylePanel(editor: Editor, host: HTMLElement) {
  const own = (item: Item): Record<string, any> => ({ ...item.style });
  const shown = (item: Item): Record<string, any> => (editor.model.scene.commands.find((c) => c.id === item.id)?.style ?? item.style) as Record<string, any>;

  /** Change the style of every chosen object that can change: `patch` sets keys; a key set to null is removed. */
  function change(patch: (style: Record<string, any>, item: Item) => void): Promise<void> {
    const ops: Op[] = editor.chosen().filter((o) => !o.locked).map((o) => {
      const style = own(o);
      patch(style, o);
      for (const k of Object.keys(style)) if (style[k] === null) delete style[k];
      return { op: "update_element", element_id: o.id, updates: { style } };
    });
    return ops.length ? editor.edit(ops) : Promise.resolve();
  }
  const set = (key: string, value: unknown) => change((s) => { s[key] = value; });

  const label = (text: string, input: HTMLElement, wide = false) => h("label", { class: "field" + (wide ? " wide" : "") }, text, input);
  function number(text: string, value: number, min: number, max: number, step: number, apply: (v: number) => void, locked: boolean, percent = false): HTMLElement {
    const input = h("input", { type: "number", min, max, step, value: String(percent ? Math.round(value * 100) : Math.round(value * 1000) / 1000), disabled: locked,
      on: { change: () => { const v = Number(input.value); if (input.value !== "" && Number.isFinite(v)) apply(clamp(percent ? v / 100 : v, min / (percent ? 100 : 1), max / (percent ? 100 : 1))); } } });
    return label(text, input);
  }
  function colour(text: string, value: string, apply: (v: string) => void, locked: boolean): HTMLElement {
    const input = h("input", { type: "color", value, disabled: locked, on: { change: () => apply(input.value) } });
    return label(text, input);
  }
  function choice(text: string, value: string, options: [string, string][], apply: (v: string) => void, locked: boolean): HTMLElement {
    const input = h("select", { disabled: locked, "aria-label": text, on: { change: () => apply(input.value) } }, ...options.map(([v, t]) => h("option", { value: v, text: t, selected: v === value })));
    return label(text, input);
  }
  const section = (title: string, ...children: (HTMLElement | null)[]) =>
    h("details", { class: "style-block", open: true }, h("summary", { text: title }), h("div", { class: "field-grid" }, ...children.filter(Boolean) as HTMLElement[]));

  function fillControls(o: Item, style: Record<string, any>, locked: boolean): HTMLElement {
    const paint = style["fill_paint"] as Paint | undefined;
    const kind = !paint ? "solid" : paint.type === "pattern" ? "pattern" : paint.type;
    const base = hexOf(style["fill"], "#427865");
    const rows: HTMLElement[] = [choice("Fill", kind, [["solid", "Solid"], ["linear", "Linear gradient"], ["radial", "Radial gradient"], ["pattern", "Pattern"]], (v) => {
      if (v === "solid") return void change((s) => { delete s["fill_paint"]; s["fill"] = hexOf(paint?.stops?.[0]?.color ?? paint?.fore, base); });
      void change((s) => { s["fill_paint"] = newPaint(v, hexOf(s["fill"] ?? base, base), s["fill_paint"]); delete s["fill"]; });
    }, locked)];
    const edit = (apply: (p: Paint) => void) => change((s) => { const p = JSON.parse(JSON.stringify(s["fill_paint"] ?? paint)) as Paint; apply(p); s["fill_paint"] = p; });
    if (paint?.type === "linear") rows.push(number("Angle °", num(paint.angle, 90), -3600, 3600, 1, (v) => void edit((p) => { p.angle = v; }), locked));
    if (paint?.type === "radial") rows.push(
      number("Centre x %", num(paint.cx, .5), -100, 200, 1, (v) => void edit((p) => { p.cx = v; }), locked, true),
      number("Centre y %", num(paint.cy, .5), -100, 200, 1, (v) => void edit((p) => { p.cy = v; }), locked, true),
      number("Radius %", num(paint.r, .5), 0, 400, 1, (v) => void edit((p) => { p.r = v; }), locked, true));
    if (paint?.type === "pattern") rows.push(
      choice("Pattern", paint.pattern ?? "stripes", [["stripes", "Stripes"], ["dots", "Dots"], ["grid", "Grid"], ["checks", "Checks"]], (v) => void edit((p) => { p.pattern = v; }), locked),
      colour("Ink", hexOf(paint.fore, "#1f2937"), (v) => void edit((p) => { p.fore = v; }), locked),
      colour("Background", hexOf(paint.back, "#ffffff"), (v) => void edit((p) => { p.back = v; }), locked),
      number("Size", num(paint.size, 12), 2, 200, 1, (v) => void edit((p) => { p.size = v; }), locked),
      number("Angle °", num((paint as any).angle, 45), -360, 360, 1, (v) => void edit((p) => { (p as any).angle = v; }), locked));
    if (paint?.stops) {
      const list = h("div", { class: "stops", role: "group", "aria-label": "Colour stops" });
      paint.stops.forEach((stop, index) => list.append(h("div", { class: "stop-row" },
        h("input", { type: "color", value: hexOf(stop.color, "#808080"), disabled: locked, "aria-label": `Stop ${index + 1} colour`, on: { change: (e) => void edit((p) => { p.stops![index]!.color = (e.target as HTMLInputElement).value; }) } }),
        h("input", { type: "number", min: 0, max: 100, step: 1, value: String(Math.round(stop.offset * 100)), disabled: locked, "aria-label": `Stop ${index + 1} position %`,
          on: { change: (e) => void edit((p) => { p.stops![index]!.offset = clamp(Number((e.target as HTMLInputElement).value) / 100, 0, 1); p.stops!.sort((a, b) => a.offset - b.offset); }) } }),
        h("input", { type: "number", min: 0, max: 100, step: 5, value: String(Math.round(num(stop.opacity, 1) * 100)), disabled: locked, "aria-label": `Stop ${index + 1} opacity %`,
          on: { change: (e) => void edit((p) => { p.stops![index]!.opacity = clamp(Number((e.target as HTMLInputElement).value) / 100, 0, 1); }) } }),
        h("button", { class: "btn small", type: "button", text: "Remove", disabled: locked || paint.stops!.length <= 2, "aria-label": `Remove stop ${index + 1}`,
          on: { click: () => void edit((p) => { p.stops!.splice(index, 1); }) } }))));
      list.append(h("button", { class: "btn small", type: "button", text: "Add stop", disabled: locked || paint.stops.length >= 16, on: { click: () => void edit((p) => {
        const stops = p.stops!, at = Math.max(0, stops.length - 2), a = stops[at]!, b = stops[at + 1]!;
        let n = stops.length + 1; while (stops.some((s) => s.id === "s" + n)) n++;
        stops.splice(at + 1, 0, { id: "s" + n, offset: (a.offset + b.offset) / 2, color: mixHex(hexOf(a.color, "#808080"), hexOf(b.color, "#808080")) });
      }) } }));
      rows.push(h("div", { class: "field wide" }, h("span", { text: "Stops: colour, position %, opacity %" }), list));
    }
    rows.push(number("Fill opacity %", num(style["fill_opacity"], 1), 0, 100, 5, (v) => void set("fill_opacity", v >= 1 ? null : v), locked, true));
    return section("Fill", ...rows);
  }

  function strokeControls(style: Record<string, any>, locked: boolean): HTMLElement {
    const dash = typeof style["stroke_dash"] === "string" ? style["stroke_dash"] : Array.isArray(style["stroke_dash"]) ? "custom" : "solid";
    return section("Stroke style",
      number("Stroke opacity %", num(style["stroke_opacity"], 1), 0, 100, 5, (v) => void set("stroke_opacity", v >= 1 ? null : v), locked, true),
      choice("Dash", dash, [["solid", "Solid"], ["dash", "Dashed"], ["dot", "Dotted"], ["dashdot", "Dash-dot"], ["longdash", "Long dash"], ...(dash === "custom" ? [["custom", "Custom"] as [string, string]] : [])],
        (v) => void set("stroke_dash", v === "solid" ? null : v === "custom" ? style["stroke_dash"] : v), locked),
      choice("Join", style["stroke_join"] ?? "miter", [["miter", "Sharp"], ["round", "Round"], ["bevel", "Bevel"]], (v) => void set("stroke_join", v === "miter" ? null : v), locked),
      choice("Ends", style["stroke_cap"] ?? "butt", [["butt", "Flat"], ["round", "Round"], ["square", "Square"]], (v) => void set("stroke_cap", v === "butt" ? null : v), locked));
  }

  /** A switch that adds or removes an effect, and its numbers once it is on. */
  function effect(title: string, key: keyof typeof DEFAULTS, style: Record<string, any>, locked: boolean, fields: [string, string, number, number, number, boolean?][], extra: HTMLElement[] = []): HTMLElement {
    const value = style[key] as Record<string, any> | undefined;
    const on = h("input", { type: "checkbox", checked: !!value, disabled: locked, on: { change: () => void set(key, on.checked ? { ...DEFAULTS[key] } : null) } });
    const body: HTMLElement[] = [h("label", { class: "switch wide" }, on, h("span", { text: title }))];
    if (value) {
      for (const [field, text, min, max, step, percent] of fields) body.push(number(text, num(value[field], (DEFAULTS[key] as any)[field]), min, max, step,
        (v) => void change((s) => { s[key] = { ...s[key], [field]: v }; }), locked, percent));
      body.push(...extra.map((make) => make));
    }
    return h("div", { class: "effect-block" }, ...body);
  }

  function effectControls(style: Record<string, any>, locked: boolean): HTMLElement {
    const shadow = style["shadow"] as Record<string, any> | undefined;
    const colourOf = (key: keyof typeof DEFAULTS, fallback: string) => colour("Colour", hexOf(style[key]?.color, fallback), (v) => void change((s) => { s[key] = { ...s[key], color: v }; }), locked);
    return section("Effects",
      effect("Shadow", "shadow", style, locked, [["x", "Across", -500, 500, 1], ["y", "Down", -500, 500, 1], ["blur", "Blur", 0, 200, 1], ["opacity", "Strength %", 0, 100, 5, true]],
        shadow ? [colourOf("shadow", "#000000"), h("label", { class: "switch wide" }, h("input", { type: "checkbox", checked: shadow["inset"] === true, disabled: locked,
          on: { change: (e) => void change((s) => { s["shadow"] = { ...s["shadow"], inset: (e.target as HTMLInputElement).checked }; }) } }), h("span", { text: "Inside the shape" }))] : []),
      effect("Glow", "glow", style, locked, [["radius", "Size", 0, 100, 1], ["opacity", "Strength %", 0, 100, 5, true]], style["glow"] ? [colourOf("glow", "#ffd24a")] : []),
      effect("Reflection", "reflection", style, locked, [["opacity", "Strength %", 0, 100, 5, true], ["gap", "Gap", 0, 200, 1], ["size", "Height %", 5, 100, 5, true]]),
      effect("Blur", "blur", style, locked, [["radius", "Radius", 0, 100, 1]]),
      choice("Blend with what is behind", style["blend"] ?? "normal", [["normal", "Normal"], ["multiply", "Multiply"], ["screen", "Screen"], ["overlay", "Overlay"], ["darken", "Darken"], ["lighten", "Lighten"]],
        (v) => void set("blend", v === "normal" ? null : v), locked));
  }

  function pictureControls(style: Record<string, any>, locked: boolean): HTMLElement {
    const adjust = (style["adjust"] ?? {}) as Record<string, number>;
    const one = (field: string, text: string, low: number, high: number) => number(text, num(adjust[field], 0), low, high, 5, (v) => void change((s) => {
      const next = { ...(s["adjust"] ?? {}), [field]: v };
      if (!next[field]) delete next[field];
      s["adjust"] = Object.keys(next).length ? next : null;
    }), locked, true);
    return section("Picture",
      one("brightness", "Brightness %", -100, 100), one("contrast", "Contrast %", -100, 100), one("saturation", "Colour %", -100, 100), one("grayscale", "Grayscale %", 0, 100),
      choice("Shape", style["mask"]?.shape ?? "none", [["none", "Rectangle"], ["ellipse", "Ellipse"], ["rounded", "Rounded"], ["diamond", "Diamond"], ["triangle", "Triangle"], ["hexagon", "Hexagon"]],
        (v) => void set("mask", v === "none" ? null : { shape: v }), locked));
  }

  /** Rebuild from the chosen object(s). One object shows its own values; several show the first and change all. */
  function panel(): void {
    const chosen = editor.chosen();
    const o = chosen[0];
    host.hidden = !o || o.kind === "group" || o.kind === "connector";
    if (host.hidden || !o) return host.replaceChildren();
    const locked = chosen.every((c) => c.locked), style = shown(o);
    const parts: HTMLElement[] = [];
    if (o.kind === "shape") parts.push(fillControls(o, style, locked), strokeControls(style, locked));
    if (o.kind === "image") parts.push(pictureControls(style, locked));
    parts.push(effectControls(style, locked));
    host.replaceChildren(...parts);
  }
  return { panel };
}
