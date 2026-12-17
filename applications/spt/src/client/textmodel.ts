/** The text model on the client: paragraphs of runs, with the same rules as the document's own text engine
 *  (`spt_richtext.py`). These are plain functions with no page in them, so the editor, the slide renderer and the tests share them.
 *  Offsets here count UTF-16 units, as the page does. Graphemes are never split by anything that moves or cuts text. */
export type RunStyle = Record<string, unknown>;
export interface Run { text: string; style?: RunStyle }
export interface ListStyle { kind: "bullet" | "number"; level?: number; marker?: string; format?: string; start?: number }
export interface Paragraph { runs: Run[]; style?: Record<string, unknown> & { list?: ListStyle } }

const BOOLS = ["bold", "italic", "underline", "strike"];
const SCRIPTS = ["baseline", "super", "sub"];
const LINK = /^(https?:\/\/|mailto:)[^\s<>"'\\]{1,2000}$/i;
const number = (v: unknown, low: number, high: number) => typeof v === "number" && Number.isFinite(v) && v >= low && v <= high;

export const safeLink = (value: unknown): value is string => typeof value === "string" && LINK.test(value);

/** Keep only the run style keys the document accepts, with values it accepts. Anything else is dropped, never passed on. */
export function cleanRun(style: unknown): RunStyle {
  const out: RunStyle = {};
  if (!style || typeof style !== "object") return out;
  for (const [key, value] of Object.entries(style as RunStyle)) {
    if (BOOLS.includes(key)) { if (typeof value === "boolean") out[key] = value; }
    else if (key === "font_family") { if (typeof value === "string" && /^[\p{L}\p{N} ._-]{1,80}$/u.test(value)) out[key] = value; }
    else if (key === "color" || key === "highlight") { if (typeof value === "string" && /^#[0-9a-f]{3,8}$/i.test(value)) out[key] = value; }
    else if (key === "font_size" || key === "font_weight") { if (number(value, 1, 1000)) out[key] = value; }
    else if (key === "letter_spacing") { if (number(value, -100, 500)) out[key] = value; }
    else if (key === "script") { if (typeof value === "string" && SCRIPTS.includes(value)) out[key] = value; }
    else if (key === "link") { if (safeLink(value)) out[key] = value; }
    else if (typeof value === "string" || typeof value === "number" || typeof value === "boolean") out[key] = value;   // other keys of older decks pass through
  }
  return out;
}

export const plain = (paragraphs: Paragraph[]): string => paragraphs.map((p) => p.runs.map((r) => r.text).join("")).join("\n");
export const lengthOf = (p: Paragraph): number => p.runs.reduce((n, r) => n + r.text.length, 0);

const same = (a: Run, b: Run) => JSON.stringify(a.style ?? {}) === JSON.stringify(b.style ?? {});

/** Join neighbouring runs that look the same and drop empty ones; an empty paragraph keeps one empty run. */
export function normalise(paragraphs: Paragraph[]): Paragraph[] {
  return paragraphs.map((p) => {
    const runs: Run[] = [];
    for (const run of p.runs) {
      if (!run.text) continue;
      const last = runs[runs.length - 1];
      if (last && same(last, run)) last.text += run.text;
      else runs.push({ ...run, style: { ...(run.style ?? {}) } });
    }
    if (!runs.length) runs.push({ text: "", style: { ...(p.runs[0]?.style ?? {}) } });
    return { ...p, runs };
  });
}

const merge = (style: RunStyle, changes: RunStyle): RunStyle => {
  const out = { ...style };
  for (const [key, value] of Object.entries(changes)) { if (value === null || value === undefined) delete out[key]; else out[key] = value; }
  return out;
};

/** Apply run style changes to the characters from `start` to `end`. `null` clears a key. Other runs are left as they are. */
export function formatRange(paragraphs: Paragraph[], start: number, end: number, changes: RunStyle): Paragraph[] {
  if (start === end) return paragraphs;
  let at = 0;
  const out = paragraphs.map((p) => {
    const runs: Run[] = [];
    for (const run of p.runs) {
      const first = at, last = at + run.text.length;
      const lo = Math.max(start, first) - first, hi = Math.min(end, last) - first;
      if (hi <= lo) runs.push(run);
      else for (const [part, inside] of [[run.text.slice(0, lo), false], [run.text.slice(lo, hi), true], [run.text.slice(hi), false]] as const)
        if (part) runs.push({ ...run, text: part, style: inside ? merge(run.style ?? {}, changes) : { ...(run.style ?? {}) } });
      at = last;
    }
    at++;
    return { ...p, runs: runs.length ? runs : p.runs };
  });
  return normalise(out);
}

export function formatParagraphs(paragraphs: Paragraph[], indices: number[], changes: Record<string, unknown>): Paragraph[] {
  return paragraphs.map((p, i) => (indices.includes(i) ? { ...p, style: merge(p.style ?? {}, changes) as Paragraph["style"] } : p));
}

/** Put `inserted` paragraphs where `start`..`end` was. The first joins the text before, the last the text after. */
export function replaceRange(paragraphs: Paragraph[], start: number, end: number, inserted: Paragraph[]): Paragraph[] {
  const pieces: { head: Paragraph[]; tail: Paragraph[] } = { head: [], tail: [] };
  let at = 0, startIndex = 0, endIndex = 0;
  paragraphs.forEach((p, i) => { const size = lengthOf(p); if (start >= at) startIndex = i; if (end >= at) endIndex = i; at += size + 1; });
  const cut = (p: Paragraph, from: number, to: number): Run[] => {
    const runs: Run[] = []; let pos = 0;
    for (const run of p.runs) {
      const a = Math.max(from, pos), b = Math.min(to, pos + run.text.length);
      if (b > a) runs.push({ ...run, text: run.text.slice(a - pos, b - pos) });
      pos += run.text.length;
    }
    return runs;
  };
  const offsetOf = (index: number) => paragraphs.slice(0, index).reduce((n, p) => n + lengthOf(p) + 1, 0);
  const headRuns = cut(paragraphs[startIndex]!, 0, start - offsetOf(startIndex));
  const tailRuns = cut(paragraphs[endIndex]!, end - offsetOf(endIndex), Infinity);
  pieces.head = paragraphs.slice(0, startIndex); pieces.tail = paragraphs.slice(endIndex + 1);
  const middle = inserted.length ? inserted : [{ runs: [] as Run[] }];
  const merged = middle.map((p, i) => ({ ...(i ? p : { ...paragraphs[startIndex], ...p, style: { ...(paragraphs[startIndex]!.style ?? {}), ...(p.style ?? {}) } }),
    runs: [...(i === 0 ? headRuns : []), ...p.runs, ...(i === middle.length - 1 ? tailRuns : [])] }));
  return normalise([...pieces.head, ...merged, ...pieces.tail]);
}

/* -------------------------------------------------------------------------------- graphemes */
type Segmenter = { segment(text: string): Iterable<{ segment: string }> };
const segmenter: Segmenter | null = (() => {
  const Ctor = (Intl as unknown as { Segmenter?: new (l?: string, o?: { granularity: string }) => Segmenter }).Segmenter;
  return Ctor ? new Ctor(undefined, { granularity: "grapheme" }) : null;
})();

/** The user-perceived characters of `text`. Uses `Intl.Segmenter`; where it is missing, a tested fallback keeps surrogate pairs,
 *  combining marks, variation selectors, skin tones, zero-width joiners and regional-indicator flag pairs together. */
export function graphemes(text: string): string[] {
  if (segmenter) return Array.from(segmenter.segment(text), (s) => s.segment);
  return fallbackGraphemes(text);
}

export function fallbackGraphemes(text: string): string[] {
  const out: string[] = [];
  const extend = /^[\p{M}\u200d\ufe0f\u{1F3FB}-\u{1F3FF}\u{E0020}-\u{E007F}]$/u;
  const flag = /^[\u{1F1E6}-\u{1F1FF}]$/u;
  let joined = false, flags = 0;
  for (const ch of text) {                       // for..of walks code points, so a surrogate pair is one item
    const last = out.length - 1;
    if (last >= 0 && ch === "\n" && out[last] === "\r") { out[last] += ch; joined = false; continue; }
    if (last >= 0 && (extend.test(ch) || joined || (flag.test(ch) && flags === 1))) {
      out[last] += ch; joined = ch === "\u200d"; flags = flag.test(ch) ? flags + 1 : 0; continue;
    }
    out.push(ch); joined = false; flags = flag.test(ch) ? 1 : 0;
  }
  return out;
}

/** UTF-16 offsets of every grapheme boundary of `text`, starting with 0 and ending with its length. */
export function boundaries(text: string): number[] {
  const out = [0];
  for (const g of graphemes(text)) out.push(out[out.length - 1]! + g.length);
  return out;
}

/* -------------------------------------------------------------------------------- lists */
const roman = (n: number) => {
  let out = "";
  for (const [value, glyph] of [[1000, "m"], [900, "cm"], [500, "d"], [400, "cd"], [100, "c"], [90, "xc"], [50, "l"], [40, "xl"], [10, "x"], [9, "ix"], [5, "v"], [4, "iv"], [1, "i"]] as const)
    while (n >= value) { out += glyph; n -= value; }
  return out;
};
const alpha = (n: number) => { let out = ""; while (n > 0) { const rest = (n - 1) % 26; out = String.fromCharCode(97 + rest) + out; n = Math.floor((n - 1) / 26); } return out; };
export function numberText(n: number, format: string): string {
  switch (format) {
    case "lower-alpha": return alpha(n);
    case "upper-alpha": return alpha(n).toUpperCase();
    case "lower-roman": return roman(n);
    case "upper-roman": return roman(n).toUpperCase();
    default: return String(n);
  }
}

/** The marker before each paragraph: a bullet, a number such as `2.` or `b.`, or "" for a plain paragraph. Same rules as the document. */
export function listLabels(paragraphs: Paragraph[]): string[] {
  const labels: string[] = [], counters = new Map<number, number>();
  for (const p of paragraphs) {
    const item = p.style?.list;
    if (!item) { counters.clear(); labels.push(""); continue; }
    const level = item.level ?? 0;
    for (const key of [...counters.keys()]) if (key > level) counters.delete(key);
    if (item.kind === "bullet") { counters.delete(level); labels.push(item.marker ?? "•"); continue; }
    const n = (counters.get(level) ?? (item.start ?? 1) - 1) + 1;
    counters.set(level, n);
    labels.push(numberText(n, item.format ?? "decimal") + ".");
  }
  return labels;
}

/* -------------------------------------------------------------------------------- pasted web text */
const BLOCKS = new Set(["P", "DIV", "LI", "H1", "H2", "H3", "H4", "H5", "H6", "BLOCKQUOTE", "TR", "UL", "OL", "PRE"]);

/** Turn pasted HTML into paragraphs, keeping only bold, italic, underline, strike, superscript, subscript, links, colors and
 *  highlight. Scripts, styles, event handlers, unknown tags and every other attribute are dropped. The page is never touched. */
export function paragraphsFromHtml(html: string, limit = 200_000): Paragraph[] {
  const doc = new DOMParser().parseFromString(html, "text/html");
  const out: Paragraph[] = [{ runs: [] }];
  let total = 0;
  const newBlock = () => { if (out[out.length - 1]!.runs.length || out.length === 0) out.push({ runs: [] }); };
  const walk = (node: Node, style: RunStyle, list: ListStyle | null) => {
    if (total > limit) return;
    if (node.nodeType === 3) {
      const text = (node.nodeValue ?? "").replace(/[\r\n\t ]+/g, " ");
      if (!text.trim() && !out[out.length - 1]!.runs.length) return;
      total += text.length;
      out[out.length - 1]!.runs.push({ text, style: { ...style } });
      return;
    }
    if (node.nodeType !== 1) return;
    const el = node as HTMLElement, tag = el.tagName;
    if (["SCRIPT", "STYLE", "NOSCRIPT", "IFRAME", "OBJECT", "EMBED", "TEMPLATE", "HEAD", "SVG", "MATH"].includes(tag)) return;
    if (tag === "BR") { out.push({ runs: [] }); return; }
    const next: RunStyle = { ...style };
    if (tag === "B" || tag === "STRONG") next["bold"] = true;
    if (tag === "I" || tag === "EM") next["italic"] = true;
    if (tag === "U") next["underline"] = true;
    if (tag === "S" || tag === "STRIKE" || tag === "DEL") next["strike"] = true;
    if (tag === "SUP") next["script"] = "super";
    if (tag === "SUB") next["script"] = "sub";
    if (tag === "A") { const href = el.getAttribute("href") ?? ""; if (safeLink(href)) next["link"] = href; }
    if (el.dataset["style"]) Object.assign(next, cleanRun(safeJson(el.dataset["style"])));      // our own copy keeps its formatting
    else {
      const css = el.style;
      if (css.fontWeight === "bold" || Number(css.fontWeight) >= 600) next["bold"] = true;
      if (css.fontStyle === "italic") next["italic"] = true;
      if (css.textDecorationLine.includes("underline")) next["underline"] = true;
      if (css.textDecorationLine.includes("line-through")) next["strike"] = true;
      const color = hex(css.color), back = hex(css.backgroundColor);
      if (color && color !== "#000000") next["color"] = color;
      if (back && back !== "#ffffff") next["highlight"] = back;
    }
    let inner = list;
    if (tag === "UL" || tag === "OL") inner = { kind: tag === "UL" ? "bullet" : "number", level: list ? Math.min(8, (list.level ?? 0) + 1) : 0 };
    const block = BLOCKS.has(tag);
    if (block) newBlock();
    if (tag === "LI" && inner) out[out.length - 1]!.style = { list: { ...inner } };
    for (const child of Array.from(el.childNodes)) walk(child, next, inner);
    if (block) newBlock();
  };
  walk(doc.body, {}, null);
  const kept = out.filter((p, i) => p.runs.length || i < out.length - 1 || out.length === 1);
  const result = kept.length ? kept : [{ runs: [] }];
  return normalise(result.map((p) => ({ ...p, runs: p.runs.length ? p.runs : [{ text: "", style: {} }] })));
}

export const paragraphsFromPlain = (text: string, limit = 200_000): Paragraph[] =>
  normalise(text.slice(0, limit).replace(/\r\n?/g, "\n").split("\n").map((line) => ({ runs: [{ text: line, style: {} }] })));

function safeJson(text: string): unknown { try { return JSON.parse(text); } catch { return null; } }
function hex(css: string): string {
  const m = /^rgba?\((\d+),\s*(\d+),\s*(\d+)(?:,\s*([\d.]+))?\)$/.exec(css.trim());
  if (!m || (m[4] !== undefined && Number(m[4]) === 0)) return "";
  return "#" + [m[1], m[2], m[3]].map((n) => Math.min(255, Number(n)).toString(16).padStart(2, "0")).join("");
}
