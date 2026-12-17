/** How the next slide comes on. The show and the editor's preview draw with the same code. */
import { s } from "./kit.js";

export const TRANSITIONS: [value: string, label: string, directed: boolean][] = [
  ["cut", "None", false], ["morph", "Morph", false], ["fade", "Fade", false], ["fade-black", "Fade through black", false], ["push", "Push", true],
  ["cover", "Cover", true], ["reveal", "Uncover", true], ["wipe", "Wipe", true], ["split", "Split", true],
  ["blinds", "Blinds", true], ["flip", "Flip", true], ["circle", "Circle", false], ["diamond", "Diamond", false],
  ["clock", "Clock", false], ["dissolve", "Dissolve", false], ["zoom", "Zoom", false], ["spin", "Spin", false],
];

const clip = (id: string, shapes: SVGElement[]) => s("clipPath", { attrs: { id } }, ...shapes);
const rect = (x: number, y: number, width: number, height: number) => s("rect", { attrs: { x, y, width, height } });

/** The part of the new slide that can be seen at `p`, for the transitions that uncover it in place. */
function window(kind: string, direction: string, p: number, w: number, h: number): SVGElement[] | null {
  const across = direction === "left" || direction === "right";
  if (kind === "wipe")
    return [rect(direction === "left" ? w * (1 - p) : 0, direction === "up" ? h * (1 - p) : 0, across ? w * p : w, across ? h : h * p)];
  if (kind === "split") return [across ? rect((w / 2) * (1 - p), 0, w * p, h) : rect(0, (h / 2) * (1 - p), w, h * p)];
  if (kind === "blinds") {
    const size = (across ? w : h) / 8, from = direction === "left" || direction === "up" ? 1 - p : 0;
    return Array.from({ length: 8 }, (_, i) =>
      across ? rect((i + from) * size, 0, size * p, h) : rect(0, (i + from) * size, w, size * p));
  }
  const cx = w / 2, cy = h / 2, reach = Math.hypot(w, h) / 2;
  if (kind === "circle") return [s("circle", { attrs: { cx, cy, r: reach * p } })];
  if (kind === "diamond") return [s("polygon", { attrs: { points: `${cx},${cy - h * p} ${cx + w * p},${cy} ${cx},${cy + h * p} ${cx - w * p},${cy}` } })];
  if (kind === "clock") {
    if (p >= 1) return [rect(0, 0, w, h)];
    const a = 2 * Math.PI * p;
    return [s("path", { attrs: { d: `M${cx} ${cy}V${cy - reach}A${reach} ${reach} 0 ${p > 0.5 ? 1 : 0} 1 ${cx + reach * Math.sin(a)} ${cy - reach * Math.cos(a)}Z` } })];
  }
  if (kind === "dissolve") {
    const cw = w / 16, ch = h / 9;
    // 89 shares no factor with 144, so this visits every tile once in a scattered order that is the same each time.
    return Array.from({ length: 144 }, (_, i) => i)
      .filter((i) => (i * 89 + 37) % 144 < p * 144)
      .map((i) => rect((i % 16) * cw - 0.5, Math.floor(i / 16) * ch - 0.5, cw + 1, ch + 1));
  }
  return null;
}

/** Everything to put on the screen `progress` (0 to 1) of the way from `outgoing` to `incoming`. */
export function transitionFrame(incoming: SVGGElement, outgoing: SVGGElement, kind: string, direction: string, progress: number, w: number, h: number): SVGElement[] {
  const linear = Math.min(1, Math.max(0, progress));
  const p = linear * linear * (3 - 2 * linear);
  const v = ({ left: [-w, 0], right: [w, 0], up: [0, -h], down: [0, h] } as Record<string, [number, number]>)[direction] ?? [-w, 0];
  const shift = (layer: SVGGElement, n: number) => layer.setAttribute("transform", `translate(${v[0]! * n} ${v[1]! * n})`);
  const about = (layer: SVGGElement, change: string) =>
    layer.setAttribute("transform", `translate(${w / 2} ${h / 2}) ${change} translate(${-w / 2} ${-h / 2})`);
  const black = () => s("rect", { attrs: { width: w, height: h, fill: "#000" } });
  const shapes = window(kind, direction, p, w, h);
  if (shapes) {
    incoming.setAttribute("clip-path", "url(#spt-transition)");
    return [outgoing, clip("spt-transition", shapes), incoming];
  }
  if (kind === "fade") incoming.setAttribute("opacity", String(linear));
  if (kind === "fade-black") {
    const first = linear < 0.5, layer = first ? outgoing : incoming;
    layer.setAttribute("opacity", String(first ? 1 - 2 * linear : 2 * linear - 1));
    return [black(), layer];
  }
  if (kind === "flip") {
    const first = p < 0.5, layer = first ? outgoing : incoming, side = Math.abs(1 - 2 * p);
    about(layer, direction === "up" || direction === "down" ? `scale(1 ${side})` : `scale(${side} 1)`);
    return [black(), layer];
  }
  if (kind === "zoom") {
    about(incoming, `scale(${0.2 + 0.8 * p})`);
    incoming.setAttribute("opacity", String(p));
  }
  if (kind === "spin") about(incoming, `rotate(${-360 * (1 - p)}) scale(${p})`);
  if (kind === "push" || kind === "cover") shift(incoming, p - 1);
  if (kind === "push" || kind === "reveal") shift(outgoing, p);
  return kind === "reveal" ? [incoming, outgoing] : [outgoing, incoming];
}
