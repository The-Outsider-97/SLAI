/** Typing into a text box or a shape on the slide, with a formatting bar.
 *
 *  The page holds the words (the browser moves the caret, takes IME text and breaks lines), while every run carries its own
 *  style in a `data-style` attribute. Formatting never goes through `execCommand`: it reads the text back as paragraphs and runs
 *  (`textmodel.ts`), changes the model, and draws it again. That keeps unaffected runs exactly as they were, and makes the bar able
 *  to say what is mixed. Undo and Redo inside the box are the box's own; leaving the box with a click or Tab commits as ONE edit,
 *  Escape throws the session away. Half-typed work is kept on disk as a draft (`draftlog.ts`). */
import { h } from "./kit.js";
import type { Style } from "./scene.js";
import { paragraphStyle, runStyle } from "./scene.js";
import {
  cleanRun, formatParagraphs, formatRange, lengthOf, listLabels, normalise, paragraphsFromHtml, paragraphsFromPlain,
  plain, replaceRange, safeLink, type Paragraph, type RunStyle,
} from "./textmodel.js";
import type { Editor, Item, Op } from "./types.js";

export interface RichOptions {
  item: Item;
  object: SVGGElement;
  /** The box's own style, as the slide draws it. */
  style: Style;
  isNew: boolean;
  grows: boolean;
  /** Told when the session ends, with the edit it made (or null when nothing changed or it was canceled). */
  onEnd(result: { committed: boolean; empty: boolean; toField: boolean }): void;
  markDirty(): void;
}

const FONTS = ["Arial", "Calibri", "Cambria", "Courier New", "Georgia", "Helvetica", "Segoe UI", "Times New Roman", "Trebuchet MS", "Verdana", "Inter", "Noto Sans"];
const parse = (text: string | undefined): Record<string, any> => { try { const v = JSON.parse(text ?? "{}"); return v && typeof v === "object" ? v : {}; } catch { return {}; } };

/** Whether this computer has the font: drawn text is measured against two fallbacks, and a real font differs from both. */
const probes = new Map<string, boolean>();
export function fontAvailable(name: string): boolean {
  if (!name || ["Arial", "serif", "sans-serif", "monospace"].includes(name)) return true;
  const known = probes.get(name);
  if (known !== undefined) return known;
  const context = document.createElement("canvas").getContext("2d");
  if (!context) return true;
  const width = (family: string) => { context.font = "72px " + family; return context.measureText("mmmmmmmmmmlli Ag 0123").width; };
  const available = ["monospace", "serif", "sans-serif"].some((base) => width(`"${name}", ${base}`) !== width(base));
  probes.set(name, available);
  return available;
}

export function richText(editor: Editor, options: RichOptions) {
  const { item, object, style, isNew, grows } = options;
  const box = item.kind === "shape" ? "shape" : "text box";
  const key = "text:" + item.id;
  const original = normalise(JSON.parse(JSON.stringify(item.payload.paragraphs ?? [{ runs: [{ text: "" }] }])) as Paragraph[]);
  const oldText = plain(original);
  /** Two texts are the same when every run says the same words in the same style, whether or not an empty style is spelled out. */
  const canon = (model: Paragraph[]): string => JSON.stringify(model.map((p) => ({ s: p.style && Object.keys(p.style).length ? p.style : null,
    r: p.runs.filter((r) => r.text).map((r) => ({ t: r.text, s: r.style && Object.keys(r.style).length ? r.style : null })) })));
  const pending: Style = {};          // box-level changes made from the bar (columns, vertical alignment), applied with the words
  let ended = false, composing = false, queued = 0;

  const layer = document.createElementNS("http://www.w3.org/2000/svg", "foreignObject");
  const root = document.createElement("div");
  root.contentEditable = "true";
  root.id = "inlineText";
  root.spellcheck = true;
  root.setAttribute("role", "textbox");
  root.setAttribute("aria-multiline", "true");
  root.setAttribute("aria-label", "Edit " + box);
  const boxStyle: Style = { ...style, font_size: style.font_size || 24, color: style.color || "#172c25" };
  Object.assign(root.style, {
    boxSizing: "border-box", padding: (style.padding ?? (item.kind === "shape" ? 6 : 0)) + "px", outline: "none", minHeight: "0", width: "100%",
    overflowWrap: "anywhere", whiteSpace: style.wrap === false ? "pre" : "pre-wrap", overflow: grows ? "hidden" : "auto",
    fontFamily: "Arial, sans-serif", lineHeight: "1.15", textAlign: style.align || (item.kind === "shape" ? "center" : "left"),
    display: "flex", flexDirection: "column", justifyContent: ({ top: "start", middle: "safe center", bottom: "safe end" } as Style)[style.vertical_align || (item.kind === "shape" ? "middle" : "top")],
  });
  // A preset's words live inside its outline (see `text_frame` in scene.ts); the editor sits exactly where they show.
  const inside = item.kind === "shape" ? (item.payload as any).text_frame : undefined;
  if (inside) { layer.setAttribute("x", String(inside.x * item.bounds.width)); layer.setAttribute("y", String(inside.y * item.bounds.height)); }
  layer.setAttribute("width", String(Math.max(32, inside ? inside.width * item.bounds.width : item.bounds.width)));
  layer.setAttribute("height", String(Math.max(32, inside ? inside.height * item.bounds.height : item.bounds.height)));
  layer.setAttribute("overflow", "visible");
  layer.append(root);
  object.append(layer);

  const applyBox = () => {
    const merged = { ...boxStyle, ...pending };
    if (Number.isFinite(merged.columns) && merged.columns > 1) root.style.columnCount = String(merged.columns); else root.style.columnCount = "";
    if (Number.isFinite(merged.column_gap)) root.style.columnGap = merged.column_gap + "px";
    root.style.justifyContent = ({ top: "start", middle: "safe center", bottom: "safe end" } as Style)[merged.vertical_align || (item.kind === "shape" ? "middle" : "top")];
    root.style.display = merged.columns > 1 ? "block" : "flex";
  };

  /* ------------------------------------------------------------------ the page <-> the model */
  function build(model: Paragraph[]): void {
    const labels = listLabels(model);
    root.replaceChildren(...model.map((p, i) => {
      const el = document.createElement("p");
      el.dataset["pstyle"] = JSON.stringify(p.style ?? {});
      el.dataset["rstyle"] = JSON.stringify(p.runs[p.runs.length - 1]?.style ?? {});
      el.style.margin = "0";
      styleBase(el);
      const marker = paragraphStyle(el, { ...(p.style ?? {}) }, boxStyle, i === 0, labels[i]!);
      if (marker) { marker.contentEditable = "false"; marker.dataset["marker"] = "1"; el.append(marker); }
      for (const run of p.runs) {
        if (!run.text) continue;
        const span = document.createElement("span");
        span.textContent = run.text;
        span.dataset["style"] = JSON.stringify(run.style ?? {});
        runStyle(span, run.style ?? {});
        if (run.style?.["link"]) { span.style.color = run.style["color"] ? "" : "#1a56c4"; span.style.textDecoration = "underline"; }
        el.append(span);
      }
      if (!lengthOf(p)) el.append(document.createElement("br"));
      return el;
    }));
    applyBox();
  }
  /** The slide's base text style for one paragraph, so the box looks exactly as it does on the slide. */
  function styleBase(el: HTMLElement): void {
    const probe = el;
    probe.style.color = boxStyle.color;
    probe.style.fontSize = boxStyle.font_size + "px";
    if (boxStyle.font_family) probe.style.fontFamily = `"${boxStyle.font_family}", Arial, sans-serif`;
    if (Number.isFinite(boxStyle.font_weight)) probe.style.fontWeight = String(boxStyle.font_weight);
    if (boxStyle.bold === true && !boxStyle.font_weight) probe.style.fontWeight = "bold";
    if (boxStyle.italic === true) probe.style.fontStyle = "italic";
    if (Number.isFinite(boxStyle.letter_spacing)) probe.style.letterSpacing = boxStyle.letter_spacing + "px";
    if (Number.isFinite(boxStyle.line_spacing)) probe.style.lineHeight = String(boxStyle.line_spacing);
    if (boxStyle.underline || boxStyle.strike) probe.style.textDecoration = [boxStyle.underline && "underline", boxStyle.strike && "line-through"].filter(Boolean).join(" ");
  }

  /** The paragraphs the page shows now. */
  function read(): Paragraph[] {
    const out: Paragraph[] = [];
    const blocks: Element[] = [];
    for (const node of Array.from(root.childNodes)) {
      if (node.nodeType === 1 && ["P", "DIV"].includes((node as Element).tagName)) blocks.push(node as Element);
      else if (node.nodeType === 3 && (node.nodeValue ?? "").trim()) { const p = document.createElement("p"); node.replaceWith(p); p.append(node); blocks.push(p); }
    }
    for (const block of blocks) {
      const own = parse((block as HTMLElement).dataset["pstyle"]);
      const rest: RunStyle = cleanRun(parse((block as HTMLElement).dataset["rstyle"]));
      let runs: Paragraph["runs"] = [];
      const lines: Paragraph["runs"][] = [runs];
      const walk = (node: Node, inherited: RunStyle) => {
        if (node.nodeType === 3) {
          // a newline typed or pasted into the text is a paragraph break; carriage returns and zero-width spaces are dropped
          (node.nodeValue ?? "").replace(/[\r\u200b]/g, "").split("\n").forEach((piece, i) => {
            if (i) { runs = []; lines.push(runs); }
            if (piece) runs.push({ text: piece, style: { ...inherited } });
          });
          return;
        }
        if (node.nodeType !== 1) return;
        const el = node as HTMLElement;
        if (el.dataset["marker"]) return;
        if (el.tagName === "BR") { if (el.nextSibling) { runs = []; lines.push(runs); } return; }
        const next = el.dataset["style"] !== undefined ? cleanRun(parse(el.dataset["style"])) : inherited;
        for (const child of Array.from(el.childNodes)) walk(child, next);
      };
      for (const child of Array.from(block.childNodes)) walk(child, rest);
      for (const line of lines) out.push({ style: { ...own } as Paragraph["style"], runs: line.length ? line : [{ text: "", style: rest }] });
    }
    return out.length ? normalise(out) : [{ runs: [{ text: "", style: {} }] }];
  }

  /** Characters between the start of the box and a point in the page. */
  function offsetOf(node: Node, offset: number): number {
    let total = 0;
    const kids = Array.from(root.children);
    const count = (el: Node, stop: Node | null, at: number): number | null => {
      if (el === stop && el.nodeType === 3) return at;
      if (el.nodeType === 3) return null;
      const e = el as HTMLElement;
      if (e.dataset?.["marker"]) return e === stop ? 0 : null;
      let sum = 0;
      const children = Array.from(el.childNodes);
      for (let i = 0; i < children.length; i++) {
        if (el === stop && i === at) return sum;
        const child = children[i]!, found = count(child, stop, at);
        if (found !== null) return sum + found;
        sum += child.nodeType === 3 ? (child.nodeValue ?? "").replace(/[\r\n​]/g, "").length : textLength(child);
      }
      return el === stop ? sum : null;
    };
    const textLength = (el: Node): number => {
      if (el.nodeType === 3) return (el.nodeValue ?? "").replace(/[\r\n​]/g, "").length;
      if ((el as HTMLElement).dataset?.["marker"]) return 0;
      return Array.from(el.childNodes).reduce((n, c) => n + textLength(c), 0);
    };
    if (node === root) { for (let i = 0; i < Math.min(offset, kids.length); i++) total += textLength(kids[i]!) + 1; return total; }
    for (const block of kids) {
      if (block.contains(node)) return total + (count(block, node, offset) ?? 0);
      total += textLength(block) + 1;
    }
    return total;
  }
  function pointAt(offset: number): { node: Node; offset: number } {
    let left = offset;
    for (const block of Array.from(root.children)) {
      const size = textLengthOf(block);
      if (left <= size) {
        const walker = document.createTreeWalker(block, NodeFilter.SHOW_TEXT, { acceptNode: (n) => ((n.parentElement?.closest("[data-marker]")) ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT) });
        let text = walker.nextNode(), last: Node | null = null;
        while (text) {
          const length = (text.nodeValue ?? "").length;
          if (left <= length) return { node: text, offset: left };
          left -= length; last = text; text = walker.nextNode();
        }
        return last ? { node: last, offset: (last.nodeValue ?? "").length } : { node: block, offset: 0 };
      }
      left -= size + 1;
    }
    return { node: root, offset: root.childNodes.length };
  }
  const textLengthOf = (el: Element): number => Array.from(el.childNodes).reduce((n, c): number =>
    n + (c.nodeType === 3 ? (c.nodeValue ?? "").replace(/[\r\n​]/g, "").length : (c as HTMLElement).dataset?.["marker"] ? 0 : c.nodeType === 1 ? textLengthOf(c as Element) : 0), 0);

  interface Sel { a: number; b: number }
  let lastSel: Sel = { a: 0, b: 0 };
  function selection(): Sel {
    const s = window.getSelection();
    if (!s || !s.rangeCount || !root.contains(s.anchorNode) || !root.contains(s.focusNode)) return lastSel;
    const a = offsetOf(s.anchorNode!, s.anchorOffset), b = offsetOf(s.focusNode!, s.focusOffset);
    lastSel = { a: Math.min(a, b), b: Math.max(a, b) };
    return lastSel;
  }
  function select(sel: Sel): void {
    const s = window.getSelection();
    if (!s) return;
    const from = pointAt(sel.a), to = pointAt(sel.b);
    const range = document.createRange();
    range.setStart(from.node, from.offset); range.setEnd(to.node, to.offset);
    s.removeAllRanges(); s.addRange(range);
    lastSel = sel;
  }

  /* ------------------------------------------------------------------ history */
  const stack: { model: Paragraph[]; sel: Sel }[] = [];
  let at = -1;
  function snapshot(force = false): void {
    window.clearTimeout(queued); queued = 0;
    const model = read(), top = stack[at];
    if (!force && top && JSON.stringify(top.model) === JSON.stringify(model)) return;
    stack.length = at + 1;
    stack.push({ model, sel: selection() });
    if (stack.length > 200) stack.shift();
    at = stack.length - 1;
  }
  const settle = (): void => { if (queued) snapshot(); };
  function restore(step: -1 | 1): void {
    settle();
    const to = at + step;
    if (to < 0 || to >= stack.length) return;
    at = to;
    const entry = stack[at]!;
    build(entry.model); select(entry.sel); changed(false); refresh();
  }

  /* ------------------------------------------------------------------ drafts and growth */
  const fit = (): void => {
    if (!grows) return;
    root.style.height = "0";
    const need = Math.max(16, root.scrollHeight);
    root.style.height = "";
    layer.setAttribute("height", String(need));
  };
  const ops = (model: Paragraph[]): Op[] => {
    const list: Op[] = [{ op: "set_rich_text", element_id: item.id, paragraphs: model }];
    if (Object.keys(pending).length) list.push({ op: "update_element", element_id: item.id, updates: { style: { ...item.style, ...pending } } });
    return list;
  };
  const keep = () => {
    const model = read(), words = plain(model).replace(/\s+/g, " ").trim();
    return { kind: "text" as const, slide: editor.model.slide.id, ops: ops(model), expect: { text: oldText },
      summary: "Text in “" + item.name + "”: " + (words.length > 60 ? words.slice(0, 60) + "…" : words || "(empty)"), preview: { text: plain(model) } };
  };
  /** Words changed: grow, remember on disk, and take a history snapshot once typing pauses. */
  function changed(typing = true): void {
    options.markDirty(); fit(); editor.draft.put(key, keep);
    if (typing) { window.clearTimeout(queued); queued = window.setTimeout(() => snapshot(), 450); }
  }

  /* ------------------------------------------------------------------ the formatting bar */
  const bar = h("div", { class: "rt-bar", attrs: { role: "toolbar", "aria-label": "Text formatting", "aria-orientation": "horizontal" } });
  const controls = new Map<string, HTMLElement>();
  const keepFocus = (el: HTMLElement) => { el.addEventListener("pointerdown", (e) => e.preventDefault()); return el; };

  function toggle(name: string, label: string, title: string, run: () => void): HTMLButtonElement {
    const b = h("button", { type: "button", class: "rt-btn", text: label, attrs: { title, "aria-label": title, "aria-pressed": "false" }, on: { click: () => { run(); root.focus(); } } }) as HTMLButtonElement;
    keepFocus(b); controls.set(name, b); return b;
  }
  const gather = (): { runs: RunStyle[]; paragraphs: Paragraph[]; model: Paragraph[]; first: number } => {
    const model = read(), { a, b } = selection();
    let pos = 0, first = -1;
    const runs: RunStyle[] = [], paragraphs: Paragraph[] = [];
    model.forEach((p, i) => {
      const size = lengthOf(p), end = pos + size;
      if (a <= end && b >= pos) { paragraphs.push(p); if (first < 0) first = i; }
      let rpos = pos;
      for (const run of p.runs) {
        const rend = rpos + run.text.length;
        if (a === b ? (a > rpos && a <= rend) || (a === rpos && rpos === pos && !p.runs[0]!.text) : (a < rend && b > rpos)) runs.push(run.style ?? {});
        rpos = rend;
      }
      pos = end + 1;
    });
    if (!runs.length) runs.push({});
    return { runs, paragraphs, model, first };
  };
  const common = (values: unknown[]) => (values.every((v) => JSON.stringify(v) === JSON.stringify(values[0])) ? values[0] : "mixed");

  /** Make the bar say what the selection holds. A value that differs across the selection shows as mixed. */
  function refresh(): void {
    if (ended) return;
    const { runs, paragraphs } = gather();
    const flag = (name: string, value: unknown) => controls.get(name)?.setAttribute("aria-pressed", value === "mixed" ? "mixed" : String(value === true));
    for (const k of ["bold", "italic", "underline", "strike"]) flag(k, common(runs.map((r) => (k === "bold" ? r["bold"] === true || Number(r["font_weight"]) >= 600 || (boxStyle.font_weight >= 600 && r["bold"] !== false) : r[k] ?? boxStyle[k] === true))));
    flag("super", common(runs.map((r) => r["script"] === "super"))); flag("sub", common(runs.map((r) => r["script"] === "sub")));
    flag("link", common(runs.map((r) => Boolean(r["link"]))));
    const font = common(runs.map((r) => r["font_family"] ?? boxStyle.font_family ?? "Arial")) as string;
    const fontBox = controls.get("font") as HTMLInputElement;
    if (document.activeElement !== fontBox) { fontBox.value = font === "mixed" ? "" : font; fontBox.placeholder = font === "mixed" ? "Mixed" : ""; }
    const size = common(runs.map((r) => r["font_size"] ?? boxStyle.font_size)) as number | string;
    const sizeBox = controls.get("size") as HTMLInputElement;
    if (document.activeElement !== sizeBox) { sizeBox.value = size === "mixed" ? "" : String(Math.round(Number(size) * 10) / 10); sizeBox.placeholder = size === "mixed" ? "—" : ""; }
    (controls.get("color") as HTMLInputElement).value = hexOf(common(runs.map((r) => r["color"] ?? boxStyle.color)) as string, "#172c25");
    (controls.get("highlight") as HTMLInputElement).value = hexOf(common(runs.map((r) => r["highlight"] ?? "")) as string, "#ffee00");
    const align = common(paragraphs.map((p) => p.style?.["align"] ?? boxStyle.align ?? (item.kind === "shape" ? "center" : "left")));
    for (const a of ["left", "center", "right", "justify"]) flag("align-" + a, align === "mixed" ? "mixed" : align === a);
    const kind = common(paragraphs.map((p) => p.style?.list?.kind ?? "none"));
    flag("bullet", kind === "mixed" ? "mixed" : kind === "bullet"); flag("number", kind === "mixed" ? "mixed" : kind === "number");
    flag("rtl", common(paragraphs.map((p) => p.style?.["direction"] === "rtl")));
    (controls.get("spacing") as HTMLSelectElement).value = String(common(paragraphs.map((p) => p.style?.["line_spacing"] ?? "")) === "mixed" ? "" : paragraphs[0]?.style?.["line_spacing"] ?? "");
    (controls.get("columns") as HTMLSelectElement).value = String(pending["columns"] ?? style.columns ?? 1);
    (controls.get("valign") as HTMLSelectElement).value = String(pending["vertical_align"] ?? style.vertical_align ?? (item.kind === "shape" ? "middle" : "top"));
    const stops = (paragraphs[0]?.style?.["tab_stops"] ?? []) as number[];
    (controls.get("tab") as HTMLInputElement).value = stops[0] ? String(stops[0]) : "";
    const lost = [...new Set(runs.map((r) => String(r["font_family"] ?? boxStyle.font_family ?? "")).filter((f) => f && !fontAvailable(f)))];
    note.textContent = lost.length ? `${lost.join(", ")} ${lost.length > 1 ? "are" : "is"} not installed on this computer; a similar font is shown. The slide keeps the name.` : "";
    note.hidden = !lost.length;
  }
  const hexOf = (value: string, fallback: string) => (/^#[0-9a-f]{6}$/i.test(value) ? value : /^#[0-9a-f]{3}$/i.test(value) ? "#" + [...value.slice(1)].map((c) => c + c).join("") : fallback);

  /** Apply run changes to the selection. A caret with nothing selected formats the word it is in. */
  function format(changes: RunStyle): void {
    const model = read();
    let { a, b } = selection();
    if (a === b) {
      const text = plain(model), re = /[\p{L}\p{N}_]+/gu;
      let m: RegExpExecArray | null, found = false;
      while ((m = re.exec(text))) if (m.index <= a && a <= m.index + m[0].length) { a = m.index; b = m.index + m[0].length; found = true; break; }
      if (!found) { editor.message("Select some text to format it.", false); return; }
    }
    setModel(formatRange(model, a, b, changes), { a, b });
  }
  const flip = (k: string, on?: boolean) => {
    const { runs } = gather();
    const all = runs.every((r) => (k === "bold" ? r["bold"] === true || Number(r["font_weight"]) >= 600 : r[k] === true));
    format(k === "bold" ? { bold: on ?? !all, font_weight: null } : { [k]: on ?? !all });
  };
  /** Which paragraphs the selection touches. */
  const touched = (model: Paragraph[], a: number, b: number): number[] => {
    let pos = 0; const picked: number[] = [];
    model.forEach((p, i) => { const end = pos + lengthOf(p); if (a <= end && b >= pos) picked.push(i); pos = end + 1; });
    return picked.length ? picked : [0];
  };
  function paragraphsOp(changes: Record<string, unknown>): void {
    const model = read(), { a, b } = selection();
    setModel(formatParagraphs(model, touched(model, a, b), changes), { a, b });
  }
  function setModel(model: Paragraph[], sel: Sel): void {
    const next = normalise(model);
    build(next); select(sel); changed(false); snapshot(true); refresh();
  }
  function list(kind: "bullet" | "number"): void {
    const { paragraphs } = gather();
    const on = paragraphs.every((p) => p.style?.list?.kind === kind);
    paragraphsOp({ list: on ? null : { kind, level: paragraphs[0]?.style?.list?.level ?? 0, ...(kind === "number" ? { format: "decimal" } : {}) } });
  }
  function indent(step: number): void {
    const model = read(), { a, b } = selection(), picked = touched(model, a, b);
    if (picked.every((i) => model[i]!.style?.list)) {
      setModel(model.map((p, i) => (picked.includes(i) ? { ...p, style: { ...p.style, list: { ...p.style!.list!, level: Math.max(0, Math.min(8, (p.style!.list!.level ?? 0) + step)) } } } : p)), { a, b });
    } else {
      const current = Number(model[picked[0]!]!.style?.["indent"] ?? 0);
      paragraphsOp({ indent: Math.max(0, Math.min(2000, current + step * 28)) || null });
    }
  }

  const row = h("div", { class: "rt-row" }), more = h("div", { class: "rt-row rt-more", attrs: { hidden: "" } });
  const note = h("div", { class: "rt-note", attrs: { role: "status" } }) as HTMLElement;
  note.hidden = true;

  const fontBox = h("input", { class: "rt-font", type: "text", attrs: { list: "rtFonts", "aria-label": "Font", placeholder: "Font" } }) as HTMLInputElement;
  const datalist = h("datalist", { attrs: { id: "rtFonts" } });
  const deckFonts = [...new Set(editor.model.scene.commands.flatMap((c) => [c.style?.font_family, ...((c.payload?.paragraphs ?? []) as Paragraph[]).flatMap((p) => p.runs.map((r) => r.style?.["font_family"]))]).filter((f): f is string => typeof f === "string"))];
  for (const f of [...new Set([...deckFonts, ...FONTS])]) datalist.append(h("option", { attrs: { value: f }, text: fontAvailable(f) ? "" : "not installed here" }));
  fontBox.addEventListener("change", () => { const v = fontBox.value.trim(); if (v) { restoreSel(); format({ font_family: v }); } else { restoreSel(); format({ font_family: null }); } });
  controls.set("font", fontBox);
  const sizeBox = h("input", { class: "rt-size", type: "number", attrs: { min: "1", max: "1000", step: "1", "aria-label": "Size" } }) as HTMLInputElement;
  sizeBox.addEventListener("change", () => { const v = sizeBox.valueAsNumber; restoreSel(); format({ font_size: Number.isFinite(v) && v > 0 ? v : null }); });
  controls.set("size", sizeBox);
  const colorBox = h("input", { class: "rt-color", type: "color", attrs: { "aria-label": "Text color", title: "Text color" } }) as HTMLInputElement;
  colorBox.addEventListener("input", () => { restoreSel(); format({ color: colorBox.value }); });
  controls.set("color", colorBox);
  const markBox = h("input", { class: "rt-color", type: "color", attrs: { "aria-label": "Highlight", title: "Highlight" } }) as HTMLInputElement;
  markBox.addEventListener("input", () => { restoreSel(); format({ highlight: markBox.value }); });
  controls.set("highlight", markBox);
  const clearMark = toggle("clear-highlight", "∅", "Remove highlight", () => format({ highlight: null }));

  let linkRow: HTMLElement;
  const linkInput = h("input", { type: "url", class: "rt-link", attrs: { "aria-label": "Link address", placeholder: "https://…" } }) as HTMLInputElement;
  function openLink(): void {
    const { runs } = gather();
    linkInput.value = String(runs.find((r) => r["link"])?.["link"] ?? "");
    linkRow.hidden = false; linkInput.focus(); linkInput.select();
  }
  const closeLink = () => { linkRow.hidden = true; root.focus(); select(lastSel); };
  const applyLink = (clear = false) => {
    if (!clear && !safeLink(linkInput.value.trim())) { linkInput.setCustomValidity("A link starts with http://, https:// or mailto:"); linkInput.reportValidity(); return; }
    linkInput.setCustomValidity("");
    linkRow.hidden = true; root.focus(); select(lastSel);
    format({ link: clear ? null : linkInput.value.trim() });
  };
  linkRow = h("div", { class: "rt-row", attrs: { hidden: "" } }, linkInput,
    h("button", { type: "button", class: "rt-btn wide", text: "Apply", on: { click: () => applyLink() } }),
    h("button", { type: "button", class: "rt-btn wide", text: "Remove", on: { click: () => applyLink(true) } }),
    h("button", { type: "button", class: "rt-btn wide", text: "Cancel", on: { click: closeLink } }));
  linkInput.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); applyLink(); } if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); closeLink(); } });

  const restoreSel = () => { root.focus(); select(lastSel); };
  const group = (...items: HTMLElement[]) => h("span", { class: "rt-group", attrs: { role: "group" } }, ...items);
  row.append(
    group(fontBox, sizeBox),
    group(toggle("bold", "B", "Bold (Ctrl+B)", () => flip("bold")), toggle("italic", "I", "Italic (Ctrl+I)", () => flip("italic")),
      toggle("underline", "U", "Underline (Ctrl+U)", () => flip("underline")), toggle("strike", "S", "Strikethrough (Ctrl+Shift+X)", () => flip("strike")),
      toggle("super", "x²", "Superscript (Ctrl+.)", () => { const on = gather().runs.every((r) => r["script"] === "super"); format({ script: on ? null : "super" }); }),
      toggle("sub", "x₂", "Subscript (Ctrl+,)", () => { const on = gather().runs.every((r) => r["script"] === "sub"); format({ script: on ? null : "sub" }); })),
    group(colorBox, markBox, clearMark, toggle("link", "🔗", "Link (Ctrl+K)", openLink)),
    group(toggle("align-left", "⇤", "Align left (Ctrl+L)", () => paragraphsOp({ align: "left" })), toggle("align-center", "↔", "Center (Ctrl+E)", () => paragraphsOp({ align: "center" })),
      toggle("align-right", "⇥", "Align right (Ctrl+R)", () => paragraphsOp({ align: "right" })), toggle("align-justify", "☰", "Justify (Ctrl+J)", () => paragraphsOp({ align: "justify" }))),
    group(toggle("bullet", "•≡", "Bulleted list (Ctrl+Shift+8)", () => list("bullet")), toggle("number", "1.", "Numbered list (Ctrl+Shift+7)", () => list("number")),
      toggle("outdent", "−", "Decrease indent (Shift+Tab)", () => indent(-1)), toggle("indent", "+", "Increase indent (Tab in a list)", () => indent(1))),
    toggle("rtl", "⇄", "Right-to-left paragraph", () => { const on = gather().paragraphs.every((p) => p.style?.["direction"] === "rtl"); paragraphsOp({ direction: on ? null : "rtl" }); }),
    toggle("more", "⋯", "More text options", () => { more.hidden = !more.hidden; controls.get("more")!.setAttribute("aria-expanded", String(!more.hidden)); }));
  const select$ = (name: string, label: string, options: [string, string][], run: (v: string) => void) => {
    const el = h("select", { attrs: { "aria-label": label, title: label } }, ...options.map(([v, t]) => new Option(t, v))) as HTMLSelectElement;
    el.addEventListener("change", () => { restoreSel(); run(el.value); });
    controls.set(name, el);
    return h("label", { class: "rt-labelled" }, h("span", { text: label }), el);
  };
  const tabBox = h("input", { type: "number", class: "rt-size", attrs: { min: "1", max: "5000", "aria-label": "Tab width", title: "Tab width in points" } }) as HTMLInputElement;
  tabBox.addEventListener("change", () => { restoreSel(); paragraphsOp({ tab_stops: tabBox.valueAsNumber > 0 ? [tabBox.valueAsNumber] : null }); });
  controls.set("tab", tabBox);
  const formatSel = select$("numfmt", "Number style", [["decimal", "1. 2. 3."], ["lower-alpha", "a. b. c."], ["upper-alpha", "A. B. C."], ["lower-roman", "i. ii. iii."], ["upper-roman", "I. II. III."]], (v) => {
    const model = read(), { a, b } = selection(), picked = touched(model, a, b);
    setModel(model.map((p, i) => (picked.includes(i) && p.style?.list?.kind === "number" ? { ...p, style: { ...p.style, list: { ...p.style.list, format: v } } } : p)), { a, b });
  });
  more.append(
    select$("spacing", "Line spacing", [["", "Box default"], ["1", "1"], ["1.15", "1.15"], ["1.5", "1.5"], ["2", "2"], ["2.5", "2.5"]], (v) => paragraphsOp({ line_spacing: v ? Number(v) : null })),
    select$("columns", "Columns", [["1", "1"], ["2", "2"], ["3", "3"], ["4", "4"]], (v) => { pending["columns"] = Number(v); applyBox(); changed(false); refresh(); }),
    select$("valign", "Vertical", [["top", "Top"], ["middle", "Middle"], ["bottom", "Bottom"]], (v) => { pending["vertical_align"] = v; applyBox(); changed(false); refresh(); }),
    h("label", { class: "rt-labelled" }, h("span", { text: "Tab width" }), tabBox), formatSel,
    toggle("clear", "Clear formatting", "Clear formatting of the selection", () => {
      const { a, b } = selection();
      if (a !== b) setModel(formatRange(read(), a, b, Object.fromEntries(["bold", "italic", "underline", "strike", "font_family", "font_size", "font_weight", "color", "highlight", "script", "link", "letter_spacing"].map((k) => [k, null]))), { a, b });
    }));
  (more.lastElementChild as HTMLElement).classList.add("wide");
  bar.append(row, linkRow, more, note, datalist);
  for (const el of Array.from(bar.querySelectorAll("button"))) keepFocus(el as HTMLElement);
  document.body.append(bar);

  const place = (): void => {
    const rect = object.getBoundingClientRect(), width = bar.offsetWidth || 360;
    const top = rect.top - bar.offsetHeight - 6;
    bar.style.top = Math.max(6, top < 6 ? rect.bottom + 6 : top) + "px";
    bar.style.left = Math.max(6, Math.min(window.innerWidth - width - 6, rect.left)) + "px";
  };
  const reposition = () => { if (!ended) place(); };
  window.addEventListener("resize", reposition);
  document.addEventListener("scroll", reposition, true);

  /* ------------------------------------------------------------------ the keyboard and the clipboard */
  const shortcut = (e: KeyboardEvent): boolean => {
    const mod = e.ctrlKey || e.metaKey, k = e.key.toLowerCase();
    if (!mod) return false;
    const run = (fn: () => void) => { e.preventDefault(); fn(); return true; };
    if (k === "b" && !e.shiftKey) return run(() => flip("bold"));
    if (k === "i" && !e.shiftKey) return run(() => flip("italic"));
    if (k === "u" && !e.shiftKey) return run(() => flip("underline"));
    if (k === "x" && e.shiftKey) return run(() => flip("strike"));
    if (e.key === ".") return run(() => controls.get("super")!.click());
    if (e.key === ",") return run(() => controls.get("sub")!.click());
    if (k === "k") return run(openLink);
    if (k === "l" && !e.shiftKey) return run(() => paragraphsOp({ align: "left" }));
    if (k === "e") return run(() => paragraphsOp({ align: "center" }));
    if (k === "r") return run(() => paragraphsOp({ align: "right" }));
    if (k === "j") return run(() => paragraphsOp({ align: "justify" }));
    if (e.shiftKey && (e.key === "&" || e.key === "7")) return run(() => list("number"));
    if (e.shiftKey && (e.key === "*" || e.key === "8")) return run(() => list("bullet"));
    if (k === "z" && !e.shiftKey) return run(() => restore(-1));
    if (k === "y" || (k === "z" && e.shiftKey)) return run(() => restore(1));
    if (k === "a") return false;
    return false;
  };
  root.addEventListener("keydown", (e) => {
    if (e.isComposing || composing) return;
    e.stopPropagation();
    if (e.key === "Escape") { e.preventDefault(); void finish(false); return; }
    if (shortcut(e)) return;
    if (e.key === "Tab") {
      e.preventDefault();
      const { paragraphs } = gather();
      if (paragraphs.every((p) => p.style?.list)) indent(e.shiftKey ? -1 : 1);
      else if (!e.shiftKey) document.execCommand("insertText", false, "\t");
      else indent(-1);
    }
  });
  root.addEventListener("keyup", (e) => { e.stopPropagation(); selection(); refresh(); });
  root.addEventListener("pointerdown", (e) => e.stopPropagation());
  root.addEventListener("pointerup", () => { selection(); refresh(); });
  root.addEventListener("contextmenu", (e) => e.stopPropagation());
  document.addEventListener("selectionchange", () => { if (!ended && root.contains(window.getSelection()?.anchorNode ?? null)) { selection(); refresh(); } });
  root.addEventListener("compositionstart", () => { composing = true; editor.draft.compose(true); });
  root.addEventListener("compositionend", () => { composing = false; editor.draft.compose(false); settleStructure(); changed(); });
  root.addEventListener("beforeinput", (e) => {
    if (e.inputType === "historyUndo") { e.preventDefault(); restore(-1); }
    else if (e.inputType === "historyRedo") { e.preventDefault(); restore(1); }
    else if (e.inputType === "insertLineBreak") { e.preventDefault(); splitAtCaret(); }
    else if (e.inputType === "insertParagraph" && !composing) {
      const { paragraphs } = gather(), { a, b } = selection();
      if (a === b && paragraphs.length === 1 && paragraphs[0]!.style?.list && !lengthOf(paragraphs[0]!)) { e.preventDefault(); paragraphsOp({ list: null }); }     // Enter on an empty item leaves the list
    }
    else if (e.inputType === "formatBold" || e.inputType === "formatItalic" || e.inputType === "formatUnderline") e.preventDefault();
  });
  function splitAtCaret(): void {
    const model = read(), { a, b } = selection();
    const next = replaceRange(model, a, b, [{ runs: [] }, { runs: [] }]);
    setModel(next, { a: a + 1, b: a + 1 });
  }
  /** After text or structure changed natively, rebuild only if the page drifted from the model (paragraph count, stray markup). */
  function settleStructure(): void {
    const stray = Array.from(root.querySelectorAll("p > :not(span):not(br):not([data-marker])")).length || root.childNodes.length !== root.children.length;
    const model = read();
    const blocks = root.children.length;
    if (blocks !== model.length || stray || Array.from(root.querySelectorAll("p")).some((p) => p.querySelector("[data-marker]") === null && Boolean(parse((p as HTMLElement).dataset["pstyle"])["list"])) ) {
      const sel = selection(); build(model); select(sel);
    }
  }
  root.addEventListener("input", (e) => {
    if (composing || (e as InputEvent).isComposing) return;
    settleStructure();
    selection(); changed(); refresh();
  });
  root.addEventListener("paste", (e) => {
    e.preventDefault();
    const data = e.clipboardData;
    if (!data) return;
    const html = data.getData("text/html"), text = data.getData("text/plain");
    let pasted: Paragraph[];
    try { pasted = html ? paragraphsFromHtml(html) : paragraphsFromPlain(text); } catch { pasted = paragraphsFromPlain(text); }
    if (!plain(pasted).trim() && text) pasted = paragraphsFromPlain(text);
    const { a, b } = selection(), model = read();
    const length = plain(pasted).length;
    setModel(replaceRange(model, a, b, pasted), { a: a + length, b: a + length });
  });
  root.addEventListener("cut", () => { window.setTimeout(() => { settleStructure(); changed(); }, 0); });
  root.addEventListener("drop", (e) => { e.preventDefault(); });         // dropping text inside the box would bypass the model
  root.addEventListener("blur", (e) => {
    const next = e.relatedTarget as Node | null;
    if (next && (bar.contains(next) || root.contains(next))) return;
    if (next instanceof Element && next.matches("input, textarea, select")) { void finish(true, true); return; }   // at once, so the panel field the person is filling is not redrawn under them
    window.setTimeout(() => {
      const now = document.activeElement;
      if (ended || bar.contains(now) || now === root) return;
      void finish(true, Boolean(now?.matches("input, textarea, select")));   // moving into a panel field keeps a new empty box for that field to fill
    }, 0);
  });
  const outside = (e: PointerEvent) => {
    const t = e.target as Node;
    if (ended || root.contains(t) || bar.contains(t) || (t as Element).closest?.("dialog,.menu")) return;
    void finish(true);
  };
  document.addEventListener("pointerdown", outside, true);

  /* ------------------------------------------------------------------ leaving */
  async function finish(commit: boolean, toField = false): Promise<void> {
    if (ended) return;
    ended = true;
    editor.draft.compose(false);
    window.clearTimeout(queued);
    const model = read();
    window.removeEventListener("resize", reposition);
    document.removeEventListener("scroll", reposition, true);
    document.removeEventListener("pointerdown", outside, true);
    layer.remove(); bar.remove();
    options.onEnd({ committed: commit, empty: !plain(model).trim(), toField });
    const now = editor.model.slide.elements.find((o) => o.id === item.id);
    if (!now) { await editor.draft.close(key, "canceled"); return; }
    const emptyBox = isNew && !toField && !plain(model).trim() && !plain(normalise(now.payload.paragraphs ?? [])).trim();
    if (!commit || emptyBox) {
      if (emptyBox) void editor.edit([{ op: "remove_element", element_id: item.id }], {}, []);
      await editor.draft.close(key, "canceled");
      return;
    }
    const changedWords = canon(model) !== canon(original), changedBox = Object.keys(pending).length > 0;
    if (!changedWords && !changedBox) { await editor.draft.close(key, "canceled"); return; }
    const before = editor.model.revision;
    void editor.draft.applied(key, before, editor.edit(ops(model)));
  }

  build(original);
  place();
  const end = plain(original).length;
  root.focus();
  stack.push({ model: original, sel: { a: 0, b: end } }); at = 0;
  select({ a: 0, b: end });
  fit();
  window.requestAnimationFrame(() => { place(); refresh(); });
  return { root, finish: (commit: boolean) => finish(commit) };
}
