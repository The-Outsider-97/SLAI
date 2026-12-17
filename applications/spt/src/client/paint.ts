/** Gradients, patterns, dashes, shadows, glow, reflection, blur, picture adjustments, masks and blend modes.
 *  The keys, their ranges and the order they combine in are defined once, by spt_paint.py; this draws them as SVG.
 *  Everything read from the document is checked here again: a number is finite and clamped, a colour is hex, a name is one of a list. */
import { s } from "./kit.js";
import type { Style } from "./scene.js";

type Defs = SVGElement[];
const num = (v: unknown, fallback: number, low = -1e9, high = 1e9): number =>
  typeof v === "number" && Number.isFinite(v) ? Math.min(high, Math.max(low, v)) : fallback;
const HEX = /^#(?:[0-9a-f]{6}|[0-9a-f]{8})$/i;
let counter = 0;
/** An id no other drawing on the page uses: a slide, its thumbnail and the show can all be on screen at once. */
export const uid = (): string => "spt-p" + (++counter).toString(36);

export function cssColor(value: unknown, opacity = 1): string {
  if (typeof value !== "string" || !HEX.test(value)) return opacity >= 1 ? "#808080" : `rgba(128,128,128,${opacity})`;
  const alpha = (value.length === 9 ? parseInt(value.slice(7, 9), 16) / 255 : 1) * opacity;
  if (alpha >= 0.9995) return "#" + value.slice(1, 7);
  const [r, g, b] = [1, 3, 5].map((i) => parseInt(value.slice(i, i + 2), 16));
  return `rgba(${r},${g},${b},${Math.round(alpha * 1e4) / 1e4})`;
}

const NAMED_DASH: Record<string, number[]> = { solid: [], dash: [4, 3], dot: [1, 2], dashdot: [4, 2, 1, 2], longdash: [8, 3] };
export function dashArray(style: Style): string | undefined {
  const dash = style["stroke_dash"];
  const width = Math.max(1, num(style["stroke_width"], 1));
  const lengths = Array.isArray(dash) ? dash.slice(0, 8).map((v) => num(v, 0, 0, 1000))
    : (NAMED_DASH[typeof dash === "string" ? dash : "solid"] ?? []).map((v) => v * width);
  return lengths.length && lengths.some((v) => v > 0) ? lengths.join(" ") : undefined;
}

/** Fill and stroke attributes beyond the colours: separate opacity, dash, join and cap. */
export function strokeAttrs(style: Style): Record<string, string | number | undefined> {
  const pick = (v: unknown, list: string[]) => (typeof v === "string" && list.includes(v) ? v : undefined);
  const fo = num(style["fill_opacity"], 1, 0, 1), so = num(style["stroke_opacity"], 1, 0, 1);
  return { "fill-opacity": fo < 1 ? fo : undefined, "stroke-opacity": so < 1 ? so : undefined, "stroke-dasharray": dashArray(style),
    "stroke-linejoin": pick(style["stroke_join"], ["miter", "round", "bevel"]), "stroke-linecap": pick(style["stroke_cap"], ["butt", "round", "square"]) };
}

function lineEnds(angle: number): [number, number, number, number] {
  const c = Math.cos((angle * Math.PI) / 180), sn = Math.sin((angle * Math.PI) / 180), half = (Math.abs(c) + Math.abs(sn)) / 2;
  return [0.5 - c * half, 0.5 - sn * half, 0.5 + c * half, 0.5 + sn * half];
}

/** The gradient or pattern as SVG, and the value to give `fill`. Nothing drawable gives undefined. */
export function paintServer(paint: any, defs: Defs): string | undefined {
  if (!paint || typeof paint !== "object") return undefined;
  const id = uid();
  if (paint.type === "pattern") {
    const n = num(paint.size, 12, 2, 200), ink = cssColor(paint.fore), angle = num(paint.angle, 45, -360, 360);
    const parts: SVGElement[] = [s("rect", { attrs: { width: n, height: n, fill: cssColor(paint.back) } })];
    if (paint.pattern === "stripes") parts.push(s("rect", { attrs: { width: n, height: n / 2, fill: ink } }));
    else if (paint.pattern === "dots") parts.push(s("circle", { attrs: { cx: n / 2, cy: n / 2, r: n / 4, fill: ink } }));
    else if (paint.pattern === "grid") parts.push(s("path", { attrs: { d: `M0 0H${n}M0 0V${n}`, stroke: ink, "stroke-width": Math.max(1, n / 10), fill: "none" } }));
    else if (paint.pattern === "checks") parts.push(s("rect", { attrs: { width: n / 2, height: n / 2, fill: ink } }), s("rect", { attrs: { x: n / 2, y: n / 2, width: n / 2, height: n / 2, fill: ink } }));
    else return undefined;
    defs.push(s("pattern", { attrs: { id, patternUnits: "userSpaceOnUse", width: n, height: n, patternTransform: angle ? `rotate(${angle})` : undefined } }, ...parts));
    return `url(#${id})`;
  }
  if (!Array.isArray(paint.stops) || paint.stops.length < 2) return undefined;
  const stops = paint.stops.slice(0, 16).map((p: any) => s("stop", { attrs: { offset: num(p?.offset, 0, 0, 1), "stop-color": cssColor(p?.color, num(p?.opacity, 1, 0, 1)) } }));
  if (paint.type === "linear") {
    const [x1, y1, x2, y2] = lineEnds(num(paint.angle, 90, -3600, 3600));
    defs.push(s("linearGradient", { attrs: { id, x1, y1, x2, y2 } }, ...stops));
  } else if (paint.type === "radial") {
    const cx = num(paint.cx, 0.5, -1, 2), cy = num(paint.cy, 0.5, -1, 2);
    defs.push(s("radialGradient", { attrs: { id, cx, cy, fx: cx, fy: cy, r: num(paint.r, 0.5, 0, 4) } }, ...stops));
  } else return undefined;
  return `url(#${id})`;
}

const fe = (tag: "feGaussianBlur" | "feOffset" | "feFlood" | "feComposite" | "feColorMatrix" | "feComponentTransfer" | "feMerge" | "feMergeNode" | "feFuncA" | "feFuncR" | "feFuncG" | "feFuncB",
  attrs: Record<string, string | number>, ...kids: SVGElement[]) => s(tag, { attrs }, ...kids);

/** Effects of an object's body, as one filter in the order: blur, shadow, glow, the picture, inner shadow. Returns the filter's value. */
export function effectFilter(style: Style, width: number, height: number, defs: Defs): string | undefined {
  const blur = num(style["blur"]?.radius, 0, 0, 100);
  const sh = style["shadow"] && typeof style["shadow"] === "object" ? style["shadow"] : null;
  const gl = style["glow"] && typeof style["glow"] === "object" ? style["glow"] : null;
  if (!blur && !sh && !gl) return undefined;
  const id = uid(), parts: SVGElement[] = [];
  parts.push(blur ? fe("feGaussianBlur", { in: "SourceGraphic", stdDeviation: blur / 2, result: "g" }) : fe("feOffset", { in: "SourceGraphic", result: "g" }));
  parts.push(fe("feColorMatrix", { in: "g", type: "matrix", values: "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0", result: "a" }));
  const layers: string[] = [];
  const shade = sh && { x: num(sh.x, 0, -500, 500), y: num(sh.y, 4, -500, 500), blur: num(sh.blur, 8, 0, 200), opacity: num(sh.opacity, 0.35, 0, 1), color: sh.color, inset: sh.inset === true };
  if (shade && !shade.inset) {
    parts.push(fe("feGaussianBlur", { in: "a", stdDeviation: shade.blur / 2, result: "sb" }), fe("feOffset", { in: "sb", dx: shade.x, dy: shade.y, result: "so" }),
      fe("feFlood", { "flood-color": cssColor(shade.color ?? "#000000"), "flood-opacity": shade.opacity, result: "sc" }), fe("feComposite", { in: "sc", in2: "so", operator: "in", result: "sh" }));
    layers.push("sh");
  }
  if (gl) {
    parts.push(fe("feGaussianBlur", { in: "a", stdDeviation: num(gl.radius, 8, 0, 100) / 2, result: "gb" }),
      fe("feFlood", { "flood-color": cssColor(gl.color ?? "#ffd24a"), "flood-opacity": num(gl.opacity, 0.6, 0, 1), result: "gc" }), fe("feComposite", { in: "gc", in2: "gb", operator: "in", result: "gl" }));
    layers.push("gl", "gl");
  }
  layers.push("g");
  if (shade?.inset) {
    parts.push(fe("feComponentTransfer", { in: "a", result: "inv" }, fe("feFuncA", { type: "table", tableValues: "1 0" })),
      fe("feGaussianBlur", { in: "inv", stdDeviation: shade.blur / 2, result: "ib" }), fe("feOffset", { in: "ib", dx: shade.x, dy: shade.y, result: "io" }),
      fe("feFlood", { "flood-color": cssColor(shade.color ?? "#000000"), "flood-opacity": shade.opacity, result: "ic" }),
      fe("feComposite", { in: "ic", in2: "io", operator: "in", result: "id" }), fe("feComposite", { in: "id", in2: "a", operator: "in", result: "in" }));
    layers.push("in");
  }
  const pad = Math.max(blur, shade ? shade.blur + Math.abs(shade.x) + Math.abs(shade.y) : 0, gl ? num(gl.radius, 8, 0, 100) : 0) * 2 + 8;
  defs.push(s("filter", { attrs: { id, filterUnits: "userSpaceOnUse", x: -pad, y: -pad, width: width + 2 * pad, height: height + 2 * pad, "color-interpolation-filters": "sRGB" } },
    ...parts, fe("feMerge", {}, ...layers.map((n) => fe("feMergeNode", { in: n })))));
  return `url(#${id})`;
}

/** Brightness and contrast as one ramp, then saturation, then grayscale (a pull towards no saturation). */
export function adjustFilter(adjust: any, defs: Defs): string | undefined {
  if (!adjust || typeof adjust !== "object") return undefined;
  const b = num(adjust.brightness, 0, -1, 1), c = num(adjust.contrast, 0, -1, 1), sat = num(adjust.saturation, 0, -1, 1), gray = num(adjust.grayscale, 0, 0, 1);
  if (!b && !c && !sat && !gray) return undefined;
  const id = uid(), slope = 1 + c, intercept = b + 0.5 - 0.5 * slope;
  const ramp = (["feFuncR", "feFuncG", "feFuncB"] as const).map((t) => fe(t, { type: "linear", slope, intercept }));
  defs.push(s("filter", { attrs: { id, x: 0, y: 0, width: "100%", height: "100%", "color-interpolation-filters": "sRGB" } },
    fe("feColorMatrix", { type: "saturate", values: Math.max(0, (1 + sat) * (1 - gray)), result: "s" }), fe("feComponentTransfer", { in: "s" }, ...ramp)));
  return `url(#${id})`;
}

export function maskPath(mask: any, w: number, h: number): string | undefined {
  const shape = mask?.shape;
  if (shape === "ellipse") return `M0 ${h / 2}A${w / 2} ${h / 2} 0 1 0 ${w} ${h / 2}A${w / 2} ${h / 2} 0 1 0 0 ${h / 2}Z`;
  if (shape === "rounded") {
    const r = Math.min(w, h) * num(mask.radius, 0.12, 0, 0.5);
    return `M${r} 0H${w - r}A${r} ${r} 0 0 1 ${w} ${r}V${h - r}A${r} ${r} 0 0 1 ${w - r} ${h}H${r}A${r} ${r} 0 0 1 0 ${h - r}V${r}A${r} ${r} 0 0 1 ${r} 0Z`;
  }
  const points: Record<string, number[][]> = { diamond: [[0.5, 0], [1, 0.5], [0.5, 1], [0, 0.5]], triangle: [[0.5, 0], [1, 1], [0, 1]],
    hexagon: [[0.25, 0], [0.75, 0], [1, 0.5], [0.75, 1], [0.25, 1], [0, 0.5]] };
  const list = typeof shape === "string" ? points[shape] : undefined;
  return list ? "M" + list.map(([x, y]) => `${x! * w} ${y! * h}`).join("L") + "Z" : undefined;
}

export const BLENDS = ["multiply", "screen", "overlay", "darken", "lighten"];
export const blendOf = (style: Style): string | undefined => (typeof style["blend"] === "string" && BLENDS.includes(style["blend"]) ? style["blend"] : undefined);

/** The mirrored copy under an object: `copy` is a second drawing of the same content. */
export function reflected(reflection: any, copy: SVGElement, width: number, height: number, defs: Defs): SVGElement | undefined {
  if (!reflection || typeof reflection !== "object") return undefined;
  const opacity = num(reflection.opacity, 0.35, 0, 1), gap = num(reflection.gap, 2, 0, 200), size = num(reflection.size, 0.5, 0.05, 1);
  const grade = uid(), mask = uid();
  defs.push(s("linearGradient", { attrs: { id: grade, x1: 0, y1: 1, x2: 0, y2: 0 } },
    s("stop", { attrs: { offset: 0, "stop-color": "#fff", "stop-opacity": opacity } }), s("stop", { attrs: { offset: 1, "stop-color": "#fff", "stop-opacity": 0 } })));
  const top = height * (1 - size);   // the copy is drawn upside down: its nearest edge is the object's bottom edge
  defs.push(s("mask", { attrs: { id: mask, maskUnits: "userSpaceOnUse", x: -4, y: top, width: width + 8, height: height * size } },
    s("rect", { attrs: { x: -4, y: top, width: width + 8, height: height * size, fill: `url(#${grade})` } })));
  return s("g", { attrs: { transform: `translate(0 ${2 * height + gap}) scale(1 -1)`, "data-reflection": "", "pointer-events": "none" } },
    s("g", { attrs: { mask: `url(#${mask})` } }, copy));
}
