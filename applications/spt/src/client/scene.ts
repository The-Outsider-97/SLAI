/** Both screens draw the same compiled native scene. Document strings become text nodes, never markup. */
import { h, s } from "./kit.js";
import { boundaries, listLabels, safeLink } from "./textmodel.js";
import { adjustFilter, blendOf, effectFilter, maskPath, paintServer, reflected, strokeAttrs, uid } from "./paint.js";

export interface Bounds { x: number; y: number; width: number; height: number }
export interface Style { [key: string]: any }
export interface Command {
  id: string; kind: string; name?: string; bounds: Bounds; style: Style; payload: any;
  /** The visible share counted from the left and the top (negative: from the right or bottom), while an effect wipes. */
  reveal?: [number, number];
  /** How much of a text box's letters, words or lines show while a typing effect runs. */
  typing?: { unit: "letter" | "word" | "line"; progress: number; cursor: boolean };
  geometry?: Geometry;
  morph?: { mode: "geometry"|"hybrid"|"crossfade"; d?: string; reason?: string;
    labels?: { paragraphs: unknown[]; style: Style; opacity: number }[] };
  transform: { rotation: number; skew_x: number; skew_y: number; scale_x: number; scale_y: number };
  accessibility: { alt_text?: string | null }; action?: { slide_id?: string } | null;
  /** Laid out by the server for a chart, diagram or connector: every screen, export and offline copy paints the same items. */
  drawing?: DrawItem[];
  /** The numbers behind a chart as rows, for screen readers and the data-table view. */
  data_table?: string[][];
  /** A table's sizes and every visible cell with its final look. */
  table?: { cols: number[]; rows: number[]; cells: TableCell[] };
  /** Art from the slide's template (master or layout): drawn under the slide's own objects and never selectable. */
  master?: boolean;
  /** An object that fills one of the layout's placeholders; `empty` ones show their `prompt` while editing and are left out of shows. */
  placeholder?: { role: string; empty: boolean; prompt?: string };
}
export type DrawItem =
  | { t: "rect"; x: number; y: number; w: number; h: number; r?: number; fill?: string; stroke?: string; sw?: number; op?: number; id?: string }
  | { t: "circle"; cx: number; cy: number; r: number; fill?: string; stroke?: string; sw?: number }
  | { t: "path"; d: string; fill?: string; stroke?: string; sw?: number; dash?: string; op?: number; id?: string }
  | { t: "text"; x: number; y: number; s: string; size: number; anchor: string; fill: string; weight?: number; rotate?: number };
export interface TableCell { r: number; c: number; rowspan: number; colspan: number; text: string; header: "col" | "row" | null; x: number; y: number; w: number; h: number;
  fill: string | null; color: string; bold: boolean; italic: boolean; underline: boolean; align: string; valign: string; size: number;
  border: { all: string | null; bottom: string | null; row_rules: boolean } }
export interface Scene { canvas: { width: number; height: number }; background: { fill?: string }; commands: Command[] }
/** The share cut from each side of a picture, and its own width over height. */
export interface Crop { left: number; top: number; right: number; bottom: number; aspect: number }
/** The slide's own look. The editor has it in styles.css; a picture of a slide and the web page need it with them. */
export const SLIDE_CSS = ".slide-text,.slide-placeholder{height:100%;width:100%;overflow:hidden;overflow-wrap:anywhere;white-space:pre-wrap;line-height:1.15;font-family:Arial,sans-serif;color:#172c25}" +
  ".slide-caret{display:inline-block;width:0;height:1em;margin-left:.04em;border-left:.08em solid currentColor;vertical-align:text-bottom}" +
  ".slide-placeholder{color:#444;background:#e8e8e8;font-size:15px;padding:5px}.slide-prompt.picture{height:100%;display:flex;align-items:center;justify-content:center;color:#8a8f98;font:15px Arial,sans-serif;text-align:center}.slide-text p{margin:0}" +
  ".slide-table{border-collapse:collapse;font-family:Arial,sans-serif;overflow:hidden}.slide-table td,.slide-table th{padding:3px 6px;overflow:hidden;overflow-wrap:anywhere;line-height:1.2;text-align:left}";

let assetSource = (id: string): string => "/api/images/" + id;
/** Where pictures come from: the server while editing, embedded data in an export. */
export function setAssetSource(source?: (id: string) => string) {
  const prior = assetSource;
  assetSource = source ?? ((id) => "/api/images/" + id);
  return prior;
}

/** Where the kept part of a cropped picture sits in a frame of width × height, following the picture's fit. */
export function shownBox(crop: Crop, fit: string, width: number, height: number): Bounds {
  const aspect = (crop.aspect * (1 - crop.left - crop.right)) / (1 - crop.top - crop.bottom);
  if (fit === "stretch" || !(width > 0) || !(height > 0)) return { x: 0, y: 0, width, height };
  const wider = aspect > width / height, byWidth = fit === "cover" ? !wider : wider;
  const w = byWidth ? width : height * aspect, ht = byWidth ? width / aspect : height;
  return { x: (width - w) / 2, y: (height - ht) / 2, width: w, height: ht };
}

export interface Vertex { id: string; x: number; y: number; cx?: number; cy?: number; dx?: number; dy?: number }
export interface Geometry { closed: boolean; component?: string; vertices: Vertex[] }
export function outlineOf(item: Pick<Command, "kind" | "payload">): Geometry | undefined {
  if (item.payload.geometry) return item.payload.geometry;
  if (item.kind==="sdrw") return item.payload.view?.outline;
  if (item.kind!=="shape" || item.payload.shape==="ellipse") return;
  const pts = item.payload.shape==="triangle" ? [[.5,0],[1,1],[0,1]] : [[0,0],[1,0],[1,1],[0,1]];
  return {closed:true,vertices:pts.map(([x,y],i)=>({id:String(i),x,y}))};
}
export function outlinePath(g: Geometry, width: number, height: number): string {
  const part = (v: Vertex) => v.cx === undefined ? "L" : v.dx === undefined
    ? "Q " + v.cx*width + " " + v.cy!*height + " "
    : "C " + v.cx*width + " " + v.cy!*height + " " + v.dx*width + " " + v.dy!*height + " ";
  return g.vertices.map((v, i) => (i ? part(v) : "M") + v.x*width + " " + v.y*height).join(" ") + (g.closed ? " Z" : "");
}

/** What an empty placeholder looks like while editing: a dashed frame and its prompt in grey. Never drawn in a show or export. */
function promptLayer(c: Command): SVGElement {
  const { width, height } = c.bounds;
  const frame = s("rect", { attrs: { width, height, fill: "none", stroke: "#8a8f98", "stroke-width": 1.5, "stroke-dasharray": "6 4", "pointer-events": "none" } });
  const words = c.placeholder?.prompt || "Click to add content";
  if (c.placeholder?.role === "image")
    return s("g", { attrs: { class: "placeholder-prompt", "pointer-events": "none" } }, frame,
      foreignBox(width, height, h("div", { class: "slide-prompt picture", text: "▣  " + words })));
  const text = textLayer({ ...c, kind: "shape", payload: { paragraphs: [{ runs: [{ text: words, style: {} }], style: {} }] } }, { ...c.style, color: "#8a8f98", opacity: 1 });
  return s("g", { attrs: { class: "placeholder-prompt", "pointer-events": "none" } }, frame, text);
}

export interface DrawOptions { selection?: Set<string>; activate?: (id: string) => void; gridStep?: number }

export const textOf = (payload: any): string =>
  (payload.paragraphs || []).map((p: any) => (p.runs || []).map((r: any) => r.text || "").join("")).join("\n");
export const notesOf = (notes: any[]): string => notes.map((n) => (typeof n === "string" ? n : (n?.text ?? ""))).join("\n");
export function color(value: unknown, fallback: string): string {
  return typeof value === "string" && /^#(?:[\da-f]{3}|[\da-f]{4}|[\da-f]{6}|[\da-f]{8})$/i.test(value) ? value : fallback;
}
const foreignBox = (width: number, height: number, child: Node): SVGElement => s("foreignObject", { attrs: { width, height } }, child);
const placeholder = (c: Command): SVGElement =>
  foreignBox(c.bounds.width, c.bounds.height, h("div", { class: "slide-placeholder", text: c.accessibility.alt_text || c.kind }));

export function styleText(node: HTMLElement, style: Style = {}): void {
  if (Number.isFinite(style["font_size"]) && style["font_size"] > 0) node.style.fontSize = style["font_size"] + "px";
  if (style["color"]) node.style.color = color(style["color"], "#172c25");
  if (typeof style.font_family === "string" && /^[\p{L}\p{N} ._-]{1,80}$/u.test(style.font_family))
    node.style.fontFamily = '"' + style.font_family + '", Arial, sans-serif';
  if (Number.isFinite(style.font_weight)) node.style.fontWeight = String(style.font_weight);
  if (Number.isFinite(style.letter_spacing)) node.style.letterSpacing = style.letter_spacing + "px";
  if (Number.isFinite(style.line_spacing)) node.style.lineHeight = String(style.line_spacing);
  if (style.underline || style.strike) node.style.textDecoration = [style.underline && "underline", style.strike && "line-through"].filter(Boolean).join(" ");
  if (!style.font_weight && style["bold"] === true) node.style.fontWeight = "bold";
  if (style["italic"] === true) node.style.fontStyle = "italic";
  if (["left", "center", "right", "justify"].includes(style["align"])) node.style.textAlign = style["align"];
}

/** Paragraph formatting shared by the slide and the editor: direction, spacing, indents, tab width and the list marker (returned, or null). */
export function paragraphStyle(p: HTMLElement, own: Style, boxStyle: Style, first: boolean, label: string): HTMLElement | null {
  styleText(p, own);
  if (own.direction === "rtl" || own.direction === "ltr" || own.direction === "auto") p.dir = own.direction;
  if (!first) p.style.marginTop = ((boxStyle.paragraph_spacing || 0) + (own.space_before || 0)) + "px";
  else if (own.space_before) p.style.marginTop = own.space_before + "px";
  if (own.space_after) p.style.marginBottom = own.space_after + "px";
  if (Number.isFinite(own.line_spacing)) p.style.lineHeight = String(own.line_spacing);
  const item = own.list;
  const left = Number.isFinite(own.indent) ? own.indent : item ? ((item.level || 0) + 1) * 28 : 0;
  const hang = Number.isFinite(own.first_line) ? own.first_line : item ? -18 : 0;
  if (left) p.style.paddingInlineStart = left + "px";
  if (hang) p.style.textIndent = hang + "px";
  if (Array.isArray(own.tab_stops) && own.tab_stops.length) p.style.tabSize = String(own.tab_stops[0]) + "px";   // the first stop sets the width of every tab
  if (!label) return null;
  const marker = h("span", { class: "slide-marker", text: label });
  Object.assign(marker.style, { display: "inline-block", textIndent: "0", minWidth: Math.max(0, -hang) + "px", paddingInlineEnd: hang < 0 ? "0" : "6px", boxSizing: "border-box" });
  if (item?.kind === "number") marker.style.fontVariantNumeric = "tabular-nums";
  return marker;
}

/** Run formatting beyond `styleText`: highlight and superscript or subscript. */
export function runStyle(span: HTMLElement, rs: Style = {}): void {
  styleText(span, rs);
  if (rs.highlight) span.style.backgroundColor = color(rs.highlight, "transparent");
  if (rs.script === "super" || rs.script === "sub") {
    span.style.verticalAlign = rs.script === "super" ? "super" : "sub";
    span.style.fontSize = Number.isFinite(rs.font_size) ? rs.font_size * .7 + "px" : ".7em";
  }
}

/** How many characters of the paragraphs (joined by one line break each) a typing effect shows at `typing.progress`. */
export function typedLength(paragraphs: string[], typing: NonNullable<Command["typing"]>): number {
  const full = paragraphs.join("\n"), progress = Math.min(1, Math.max(0, typing.progress));
  if (progress >= 1) return full.length;
  const ends: number[] = [];
  if (typing.unit === "word") for (const m of full.matchAll(/\S+/g)) ends.push(m.index! + m[0].length);
  else if (typing.unit === "line") {
    let at = 0;
    for (const text of paragraphs) { ends.push(at + text.length); at += text.length + 1; }
  } else {                // letters: whole characters as people see them, never half an emoji or a letter without its accent
    const marks = boundaries(full);
    return marks[Math.round(progress * (marks.length - 1))]!;
  }
  const count = Math.round(progress * ends.length);
  return count ? ends[count - 1]! : 0;
}

const fits = new Map<string, number>();
/** A font that arrives late changes how text breaks, so earlier fitted sizes are no longer right. */
if (typeof document !== "undefined" && document.fonts) document.fonts.addEventListener("loadingdone", () => fits.clear());
function textLayer(c: Command, style: Style): SVGElement {
  // A preset's words stay inside its outline (not in a bubble's tail or a star's points): `text_frame` is that part of the box.
  const frame = c.kind === "shape" ? (c.payload as any).text_frame : undefined;
  const whole = c.bounds, box = frame ? { x: frame.x * whole.width, y: frame.y * whole.height, width: frame.width * whole.width, height: frame.height * whole.height }
    : { x: 0, y: 0, width: whole.width, height: whole.height };
  const { width, height } = box, pad = style.padding ?? (c.kind === "shape" ? 6 : 0);
  const body = h("div", { class: "slide-text" }), block = h("div");
  styleText(body, style);
  const overflow = style.text_fit === "grow" ? "visible" : style.overflow_mode || "clip";
  Object.assign(body.style, { boxSizing: "border-box", padding: pad+"px", display: "flex", flexDirection: "column",
    overflow: overflow === "clip" ? "hidden" : overflow === "scroll" ? "auto" : "visible",
    whiteSpace: style.wrap === false ? "pre" : "pre-wrap", justifyContent: ({top:"start",middle:"safe center",bottom:"safe end"} as Style)[style.vertical_align || (c.kind === "shape" ? "middle" : "top")] });
  block.style.flex = "none";
  if (Number.isFinite(style.columns) && style.columns > 1) {
    block.style.columnCount = String(Math.min(8, Math.floor(style.columns)));
    block.style.columnGap = (Number.isFinite(style.column_gap) ? style.column_gap : 18) + "px";
  }
  if (c.kind === "shape" && !style.align) body.style.textAlign = "center";
  const typing = c.typing, paragraphs: any[] = c.payload.paragraphs || [];
  const cut = typing ? typedLength(paragraphs.map((q) => (q.runs || []).map((r: any) => r.text || "").join("")), typing) : Infinity;
  let caret = Boolean(typing?.cursor && typing.progress > 0 && typing.progress < 1), offset = 0;
  const labels = listLabels(paragraphs);
  paragraphs.forEach((paragraph, index) => {
    const own = paragraph.style || {}, p = h("p");
    const marker = paragraphStyle(p, own, style, !block.childElementCount, labels[index]);
    if (marker) p.append(marker);
    for (const run of paragraph.runs || []) {
      const text: string = run.text || "", shown = Math.max(0, Math.min(text.length, cut - offset));
      const part = (value: string, hidden = false) => {
        const rs = run.style || {};
        const span = h("span", { text: value });
        runStyle(span, rs);
        if (hidden) span.style.visibility = "hidden";
        if (typeof rs.link === "string" && safeLink(rs.link) && !hidden) {
          const link = h("a", { attrs: { href: rs.link, target: "_blank", rel: "noopener noreferrer" } }, span);
          if (!rs.color) link.style.color = "#1a56c4";
          link.style.textDecoration = "underline";
          return link;
        }
        return span;
      };
      if (shown === text.length) p.append(part(text));
      else {      // the rest keeps its place, so the words do not move while the rest is typed
        if (shown) p.append(part(text.slice(0, shown)));
        if (caret && cut <= offset + text.length) { p.append(h("span", { class: "slide-caret" })); caret = false; }
        p.append(part(text.slice(shown), true));
      }
      if (caret && shown === text.length && cut === offset + text.length) { p.append(h("span", { class: "slide-caret" })); caret = false; }
      offset += text.length;
    }
    offset++;
    if (!p.textContent) p.append(h("br"));
    block.append(p);
  });
  body.append(block);
  if (style.text_fit === "auto" && width > 2*pad && height > 2*pad) {
    const key = JSON.stringify([c.payload.paragraphs, width, height, body.style.cssText, style.paragraph_spacing]);
    let ratio = fits.get(key);
    if (!ratio) {
      const probe = body.cloneNode(true) as HTMLDivElement;
      Object.assign(probe.style, {position:"fixed", visibility:"hidden", width:width+"px", height:height+"px", left:"-100000px"});
      document.body.append(probe);
      let lo = .01, hi = 1;
      for (let i=0; i<9; i++) {
        const mid = i ? (lo+hi)/2 : 1;
        (probe.firstChild as HTMLElement).style.zoom = String(mid);
        if (probe.scrollHeight <= probe.clientHeight+1 && probe.scrollWidth <= probe.clientWidth+1) lo = mid;
        else hi = mid;
        if (lo === 1) break;
      }
      probe.remove();
      ratio = lo;
      if (fits.size >= 128) fits.delete(fits.keys().next().value!);
      if (key.length <= 16000) fits.set(key, ratio);
    }
    block.style.zoom = String(ratio);
  }
  return s("foreignObject", { attrs: { x: box.x, y: box.y, width, height, overflow: overflow === "visible" ? "visible" : "hidden" } }, body);
}

function textContent(c: Command): SVGElement {
  const fade = c.style.font_transition;
  if (!fade) return textLayer(c, c.style);
  return s("g", {}, ...[fade.from, fade.to].map((font_family, i) =>
    s("g", { attrs: { opacity: i ? fade.mix : 1-fade.mix } }, textLayer(c, { ...c.style, font_family }))));
}

function content(c: Command): SVGElement {
  const { width, height } = c.bounds;
  const { payload, style } = c;
  if (c.morph?.d) {
    const path = s("path", {attrs:{d:c.morph.d, "fill-rule":"evenodd", "data-morph":c.morph.mode,
      fill:color(style.fill,"none"), stroke:color(style.stroke,"none"), "stroke-width":style.stroke_width ?? 1}});
    return s("g", {}, path, ...(c.morph.labels || []).map(label =>
      s("g", {attrs:{opacity:label.opacity}}, textLayer({...c, kind:"shape", payload:label}, label.style))));
  }
  const shape = c.geometry || payload.geometry;
  if (c.kind === "text") return textContent(c);
  if (c.kind === "shape" || (c.kind === "sdrw" && shape)) {
    const defs: SVGElement[] = [];
    const served = c.kind === "shape" && style.fill_paint ? paintServer(style.fill_paint, defs) : undefined;
    const paints = { fill: served ?? color(style.fill, c.kind === "sdrw" || shape?.closed === false ? "none" : "#427865"),
      stroke: color(style.stroke, shape?.closed === false || c.kind === "sdrw" ? "#26394a" : "none"), "stroke-width": style.stroke_width ?? 1, ...strokeAttrs(style) };
    const outline = shape ? s("path", { attrs: { d: [shape, ...(c.kind === "shape" ? payload.contours || [] : [])]
        .map(g => outlinePath(g, width, height)).join(" "), "fill-rule":"evenodd", ...paints } })
      : payload.shape === "ellipse" ? s("ellipse", { attrs: { cx: width / 2, cy: height / 2, rx: width / 2, ry: height / 2, ...paints } })
      : payload.shape === "triangle" ? s("polygon", { attrs: { points: [width/2,0,width,height,0,height].join(" "), ...paints } })
      : s("rect", { attrs: { width, height, ...paints, rx: style.corner_radius || 0 } });
    return payload.paragraphs || defs.length ? s("g", {}, ...defs, outline, ...(payload.paragraphs ? [textContent(c)] : [])) : outline;
  }
  if (["image", "sdrw"].includes(c.kind) && /^sha256-[a-f\d]{64}$/.test(payload.asset_id)) {
    const fit: Record<string, string> = { cover: "xMidYMid slice", stretch: "none", contain: "xMidYMid meet" };
    const crop = payload.crop as Crop | undefined;
    // A cropped picture is drawn on a 1000 × 1000 sheet, of which a window shows the kept part.
    const node = s("image", { attrs: { width: crop ? 1000 : width, height: crop ? 1000 : height, href: assetSource(payload.asset_id), preserveAspectRatio: crop ? "none" : fit[payload.fit] || "xMidYMid meet" } });
    node.addEventListener("error", () => node.replaceWith(placeholder(c)), { once: true });
    return finishPicture(c, crop ? cropped(node, crop, payload.fit || "contain", width, height) : node, width, height);
  }
  if (c.kind === "table" && c.table) return foreignBox(width, height, tableNode(c));
  if (c.drawing) return drawn(c);
  return placeholder(c);
}

function cropped(node: SVGElement, crop: Crop, fit: string, width: number, height: number): SVGElement {
  const box = shownBox(crop, fit, width, height);
  const view = [crop.left, crop.top, 1 - crop.left - crop.right, 1 - crop.top - crop.bottom].map((v) => v * 1000).join(" ");
  return s("svg", { attrs: { width, height, overflow: "hidden" } },
    s("svg", { attrs: { ...box, viewBox: view, preserveAspectRatio: "none", overflow: "hidden" } }, node));
}

/** A picture's non-destructive adjustments and mask: the file is never changed, only how it is shown. */
function finishPicture(c: Command, picture: SVGElement, width: number, height: number): SVGElement {
  const defs: SVGElement[] = [];
  const filter = adjustFilter(c.style["adjust"], defs);
  if (filter) picture.setAttribute("filter", filter);
  const path = maskPath(c.style["mask"], width, height);
  if (!defs.length && !path) return picture;
  const outer = s("g", {}, ...defs);
  if (path) {
    const id = uid();
    outer.append(s("clipPath", { attrs: { id } }, s("path", { attrs: { d: path } })));
    outer.append(s("g", { attrs: { "clip-path": `url(#${id})` } }, picture));
  } else outer.append(picture);
  return outer;
}

/** A chart, diagram or connector: the server's items as SVG, with a title and description for assistive technology. */
export function drawn(c: Command): SVGElement {
  const group = s("g", { attrs: { role: "img", "aria-label": c.accessibility.alt_text || c.kind } }, s("title", { text: c.accessibility.alt_text || c.kind }));
  for (const item of c.drawing || []) {
    const paint: Record<string, string | number | undefined> = { fill: item.t === "text" ? item.fill : item.fill || "none",
      stroke: item.t === "text" ? undefined : item.stroke || "none", "stroke-width": item.t === "text" ? undefined : item.sw ?? 1 };
    if ("op" in item && item.op !== undefined && item.op !== 1) paint["fill-opacity"] = item.op;
    if (item.t === "rect") group.append(s("rect", { attrs: { x: item.x, y: item.y, width: item.w, height: item.h, rx: item.r || 0, ...paint, "data-node": item.id } }));
    else if (item.t === "circle") group.append(s("circle", { attrs: { cx: item.cx, cy: item.cy, r: item.r, ...paint } }));
    else if (item.t === "path") group.append(s("path", { attrs: { d: item.d, ...paint, "stroke-dasharray": item.dash, "stroke-linejoin": "round", "stroke-linecap": "round", "data-node": item.id } }));
    else group.append(s("text", { attrs: { x: item.x, y: item.y, "font-size": item.size, "text-anchor": item.anchor, "font-weight": item.weight ?? 400, "font-family": "Arial, sans-serif",
      fill: item.fill, transform: item.rotate ? `rotate(${item.rotate} ${item.x} ${item.y})` : undefined }, text: item.s }));
  }
  if (c.kind === "chart" && c.data_table) group.append(s("desc", { text: c.data_table.map((row) => row.join(", ")).join("; ") }));
  return group;
}

/** A table as a real table: header cells carry their scope so a screen reader announces the column or row a cell sits under. */
export function tableNode(c: Command): HTMLElement {
  const laid = c.table!;
  const grid = h("table", { class: "slide-table spt-table", attrs: { "aria-label": c.accessibility.alt_text || "Table" }, css: { "table-layout": "fixed", width: c.bounds.width + "px", height: c.bounds.height + "px" } },
    h("colgroup", {}, ...laid.cols.map((w) => h("col", { css: { width: w + "px" } }))));
  const rows: HTMLTableRowElement[] = laid.rows.map((hh) => { const tr = h("tr", { css: { height: hh + "px" } }) as HTMLTableRowElement; grid.append(tr); return tr; });
  for (const cell of [...laid.cells].sort((a, b) => a.r - b.r || a.c - b.c)) {
    const node = h(cell.header ? "th" : "td", { text: cell.text, attrs: { rowspan: cell.rowspan > 1 ? cell.rowspan : null, colspan: cell.colspan > 1 ? cell.colspan : null,
      scope: cell.header === "col" ? (cell.colspan > 1 ? "colgroup" : "col") : cell.header === "row" ? "row" : null, "data-r": cell.r, "data-c": cell.c },
      css: { "background-color": cell.fill ?? "transparent", color: cell.color, "font-weight": cell.bold ? "700" : "400", "font-style": cell.italic ? "italic" : "normal",
        "text-decoration": cell.underline ? "underline" : "none", "text-align": cell.align, "vertical-align": cell.valign === "middle" ? "middle" : cell.valign, "font-size": cell.size + "px",
        border: cell.border.all ? `1px solid ${cell.border.all}` : "0", "border-bottom": cell.border.all ? `1px solid ${cell.border.all}` : cell.border.bottom ? `1.5px solid ${cell.border.bottom}` : cell.border.row_rules ? "1px solid #dde3e8" : "0" } });
    rows[cell.r]!.append(node);
  }
  return grid;
}

/** An object's content with its opacity, cut to the revealed part. */
function body(c: Command): SVGElement {
  const opacity = Number.isFinite(c.style["opacity"]) ? Math.min(1, Math.max(0, c.style["opacity"])) : 1;
  let inner = content(c);
  if (c.reveal) {
    const part = (share: number, size: number): [number, number] => [share < 0 ? size * (1 + share) : 0, size * Math.min(1, Math.abs(share))];
    const [x, width] = part(c.reveal[0], c.bounds.width), [y, height] = part(c.reveal[1], c.bounds.height);
    inner = s("svg", { attrs: { x, y, width, height, viewBox: `${x} ${y} ${width} ${height}`, overflow: "hidden" } }, inner);
  }
  const defs: SVGElement[] = [];
  const filter = effectFilter(c.style, c.bounds.width, c.bounds.height, defs);
  const shown = filter ? s("g", { attrs: { filter } }, inner) : inner;
  const mirror = c.style["reflection"] ? reflected(c.style["reflection"], content(c), c.bounds.width, c.bounds.height, defs) : undefined;
  const blend = blendOf(c.style);
  return s("g", { attrs: { opacity, "data-body": "" }, css: blend ? { "mix-blend-mode": blend } : undefined }, ...defs, shown, ...(mirror ? [mirror] : []));
}
export const place = (c: Command, { x, y }: Bounds): string => {
  const t = c.transform;
  return `translate(${x} ${y}) rotate(${t.rotation}) skewX(${t.skew_x}) skewY(${t.skew_y}) scale(${t.scale_x} ${t.scale_y})`;
};

/** Show a drawn object at another size and place while a handle is being dragged. */
export function resizeNode(node: SVGGElement, command: Command, bounds: Bounds): void {
  const sized = { ...command, bounds };
  node.setAttribute("transform", place(command, bounds));
  for (const box of node.querySelectorAll(":scope > rect")) {
    box.setAttribute("width", String(bounds.width));
    box.setAttribute("height", String(bounds.height));
  }
  const image = node.querySelector("image");
  if (image && !command.payload.crop) {   // the same element, so the picture is not fetched again
    image.setAttribute("width", String(bounds.width));
    image.setAttribute("height", String(bounds.height));
  } else node.querySelector(":scope > [data-body]")?.replaceWith(body(sized));
}

export function draw(scene: Scene, { selection, activate, gridStep }: DrawOptions = {}): SVGGElement {
  const { width: cw, height: ch } = scene.canvas;
  const layer = s("g");
  layer.append(s("rect", { attrs: { width: cw, height: ch, fill: color(scene.background.fill, "#ffffff") } }));
  if (selection && gridStep) {
    layer.append(
      s("pattern", { attrs: { id: "spt-grid", width: gridStep, height: gridStep, patternUnits: "userSpaceOnUse" } },
        s("circle", { attrs: { cx: 1, cy: 1, r: 0.9, fill: "#555" } })),
      s("rect", { attrs: { width: cw, height: ch, fill: "url(#spt-grid)", opacity: 0.4, "pointer-events": "none" } }),
    );
  }
  for (const c of scene.commands) {
    const { width, height } = c.bounds;
    if (c.master) {   // template art: shown, but nothing to select or click
      layer.append(s("g", { attrs: { transform: place(c, c.bounds), "pointer-events": "none", "data-master": "" } }, body(c)));
      continue;
    }
    const opacity = Number.isFinite(c.style["opacity"]) ? c.style["opacity"] : 1;
    const node = s("g", { attrs: { transform: place(c, c.bounds), "data-object": c.id } },
      s("rect", { attrs: { width, height, fill: "transparent" } }),
      body(c));
    if (c.morph?.d) {
      node.setAttribute("role","img");
      node.setAttribute("aria-label",c.accessibility.alt_text || (c.kind==="text" && textOf(c.payload)) || c.name || "Morphing object");
    }
    if (c.morph?.reason) {
      node.setAttribute("data-morph-fallback", c.morph.mode);
      node.append(s("title", {text:c.morph.reason}));
    }
    if (selection && c.placeholder?.empty) node.append(promptLayer(c));
    if (selection) {
      node.classList.add("object-hit");
      if (selection.has(c.id)) node.append(s("rect", { attrs: { width, height, class: "selection" } }));
    } else if (activate && c.action && opacity > 0) {
      node.classList.add("show-link");
      node.setAttribute("role", "link");
      node.setAttribute("tabindex", "0");
      node.setAttribute("aria-label", c.accessibility.alt_text || (c.kind === "text" && textOf(c.payload)) || c.name || "Go to linked slide");
      node.addEventListener("click", (e) => { e.stopPropagation(); activate(c.id); });
      node.addEventListener("keydown", (e) => {
        if (e.key !== "Enter" && e.key !== " ") return;
        e.preventDefault();
        e.stopPropagation();
        activate(c.id);
      });
    } else node.setAttribute("pointer-events", "none");
    layer.append(node);
  }
  return layer;
}

export interface FrameParts { commands: Partial<Command>[]; background?: Scene["background"] }
/** Restore immutable content from its own slide for live previews and offline route samples. */
export function frameReader(source:Scene, destination:Scene) {
  const known = new Map([...source.commands,...destination.commands].map(c=>[c.id,c]));
  return (frame:FrameParts):Scene => ({...destination, background:frame.background || destination.background,
    commands:frame.commands.flatMap(part=>{
      const c=known.get(part.id!);
      return c ? [{...c,...part}] : [];
    })});
}

export function display(surface: SVGSVGElement, scene: Scene, options: DrawOptions = {}): void {
  surface.setAttribute("viewBox", `0 0 ${scene.canvas.width} ${scene.canvas.height}`);
  surface.replaceChildren(draw(scene, options));
}
