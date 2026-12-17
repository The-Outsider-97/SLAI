/** The Data tab: charts, tables, diagrams and connectors. Everything drawn is laid out by the server (`spt_charts.py`, `spt_tables.py`,
 *  `spt_diagrams.py`, `spt_connectors.py`), so a dialog's preview, the slide, a show, the offline copy and the exports show the same picture.
 *  This file only gathers what the person types, previews it, and sends one edit per gesture. */
import { h, labelled, openDialog, queryString } from "./kit.js";
import { drawn, type Command, type DrawItem } from "./scene.js";
import type { Editor, Item } from "./types.js";

interface Describe { charts: string[]; table_styles: string[]; diagrams: string[]; routes: string[]; anchors: string[] }
interface Imported { rows: string[][]; source: { name: string; format: string; digest: string; rows: number }; compare?: Compare; same?: boolean }
interface Compare { changed: number; rows_added: number; rows_removed: number; columns_added: number; columns_removed: number }
type Grid = string[][];
const LABELS: Record<string, string> = { column: "Column", bar: "Bar", line: "Line", area: "Area", pie: "Pie", donut: "Donut", scatter: "Scatter", radar: "Radar", heatmap: "Heatmap",
  hierarchy: "Hierarchy", process: "Process", timeline: "Timeline", cycle: "Cycle", pyramid: "Pyramid", matrix: "Matrix", relationship: "Relationship",
  grid: "Grid", banded: "Banded rows", minimal: "Minimal", plain: "Plain" };
const label = (id: string) => LABELS[id] ?? id;
const ANCHOR_LABEL: Record<string, string> = { top: "Top", bottom: "Bottom", left: "Left", right: "Right", center: "Centre", top_left: "Top left", top_right: "Top right", bottom_left: "Bottom left", bottom_right: "Bottom right" };

/** The chart's numbers as an editable grid: series run across the top, categories down the side (scatter: x first). */
export function chartGrid(payload: any): Grid {
  const series: any[] = payload.series || [];
  const name = (s: any, i: number) => s.name || `Series ${i + 1}`;
  if (payload.chart_type === "scatter") {
    const longest = Math.max(1, ...series.map((s) => (s.points || []).length));
    return [["X", ...series.map(name)], ...Array.from({ length: longest }, (_, k) => [String(series[0]?.points?.[k]?.[0] ?? ""), ...series.map((s) => String(s.points?.[k]?.[1] ?? ""))])];
  }
  const count = Math.max((payload.categories || []).length, ...series.map((s) => (s.values || []).length));
  const cats: string[] = Array.from({ length: count }, (_, k) => payload.categories?.[k] ?? String(k + 1));
  return [["", ...series.map(name)], ...cats.map((c, k) => [c, ...series.map((s) => String(s.values?.[k] ?? ""))])];
}

const fromClipboard = (text: string): Grid => text.replace(/\r\n?/g, "\n").replace(/\n$/, "").split("\n").map((line) => line.split("\t"));

/** A table of inputs. Arrow keys, Enter and Tab move between cells; pasting spreadsheet cells fills from the cell in focus. */
function gridEditor(grid: Grid, options: { onChange: () => void; headerRow?: boolean; label: string }) {
  const table = h("table", { class: "data-grid", attrs: { "aria-label": options.label } }) as HTMLTableElement;
  const inputs = (): HTMLInputElement[][] => [...table.rows].map((r) => [...r.querySelectorAll<HTMLInputElement>("input")]);
  const draw = (focus?: [number, number]) => {
    table.replaceChildren();
    const width = Math.max(1, ...grid.map((r) => r.length));
    const head = table.createTHead().insertRow();
    head.append(h("th", { attrs: { scope: "col" }, text: "" }), ...Array.from({ length: width }, (_, c) => h("th", { attrs: { scope: "col" }, text: String.fromCharCode(65 + (c % 26)) + (c >= 26 ? String(Math.floor(c / 26)) : "") })));
    const body = table.createTBody();
    grid.forEach((row, r) => {
      const tr = body.insertRow();
      tr.append(h("th", { attrs: { scope: "row" }, text: String(r + 1) }));
      for (let c = 0; c < width; c++) {
        const input = h("input", { type: "text", class: "data-cell", attrs: { "aria-label": `Row ${r + 1}, column ${c + 1}`, "data-r": r, "data-c": c, autocomplete: "off" } }) as HTMLInputElement;
        input.value = row[c] ?? "";
        input.addEventListener("input", () => { grid[r]![c] = input.value; options.onChange(); });
        input.addEventListener("paste", (e) => {
          const text = e.clipboardData?.getData("text/plain") ?? "";
          if (!/[\t\n]/.test(text.trim())) return;
          e.preventDefault();
          const pasted = fromClipboard(text);
          pasted.forEach((line, i) => line.forEach((value, j) => {
            while (grid.length <= r + i) grid.push(Array.from({ length: width }, () => ""));
            const row = grid[r + i]!;
            while (row.length <= c + j) row.push("");
            row[c + j] = value;
          }));
          const wide = Math.max(...grid.map((x) => x.length));
          for (const x of grid) while (x.length < wide) x.push("");
          draw([r, c]);
          options.onChange();
        });
        input.addEventListener("keydown", (e) => {
          const move = (dr: number, dc: number) => { e.preventDefault(); inputs()[r + dr]?.[c + dc]?.focus(); inputs()[r + dr]?.[c + dc]?.select(); };
          if (e.key === "Enter") { e.stopPropagation(); move(e.shiftKey ? -1 : 1, 0); }
          else if (e.key === "ArrowDown") move(1, 0);
          else if (e.key === "ArrowUp") move(-1, 0);
          else if (e.key === "ArrowRight" && input.selectionStart === input.value.length) move(0, 1);
          else if (e.key === "ArrowLeft" && input.selectionStart === 0) move(0, -1);
        });
        tr.append(h("td", {}, input));
      }
    });
    if (focus) inputs()[focus[0]]?.[focus[1]]?.focus();
  };
  draw();
  const here = (): [number, number] => {
    const at = document.activeElement as HTMLInputElement | null;
    return at && table.contains(at) ? [Number(at.dataset.r), Number(at.dataset.c)] : [grid.length - 1, Math.max(...grid.map((r) => r.length)) - 1];
  };
  return {
    table, draw,
    addRow: () => { const [r] = here(); grid.splice(r + 1, 0, Array.from({ length: Math.max(...grid.map((x) => x.length)) }, () => "")); draw([r + 1, 0]); options.onChange(); },
    addColumn: () => { const [, c] = here(); for (const row of grid) row.splice(c + 1, 0, ""); draw([0, c + 1]); options.onChange(); },
    removeRow: () => { if (grid.length <= 1) return; const [r] = here(); grid.splice(r, 1); draw([Math.min(r, grid.length - 1), 0]); options.onChange(); },
    removeColumn: () => { if (grid[0]!.length <= 1) return; const [, c] = here(); for (const row of grid) row.splice(c, 1); draw([0, Math.min(c, grid[0]!.length - 1)]); options.onChange(); },
  };
}

function field(text: string, control: HTMLElement, hint?: string): HTMLElement {
  return labelled(text, control, hint ? { hint } : undefined) as HTMLElement;
}
const select = (id: string, options: [string, string][], value: string): HTMLSelectElement => {
  const node = h("select", { id }, ...options.map(([v, t]) => h("option", { value: v, text: t }))) as HTMLSelectElement;
  node.value = value;
  return node;
};
const number = (id: string, value: unknown, extra: Record<string, unknown> = {}): HTMLInputElement => {
  const node = h("input", { type: "number", id, attrs: { step: "any", ...extra } }) as HTMLInputElement;
  node.value = value === undefined || value === null ? "" : String(value);
  return node;
};
const text = (id: string, value: unknown, max = 200): HTMLInputElement => {
  const node = h("input", { type: "text", id, attrs: { maxlength: max } }) as HTMLInputElement;
  node.value = String(value ?? "");
  return node;
};
const boxOf = (label: HTMLElement): HTMLInputElement => label.querySelector("input")!;
const check = (id: string, value: boolean, caption: string): HTMLElement => {
  const box = h("input", { type: "checkbox", id }) as HTMLInputElement;
  box.checked = value;
  return h("label", { class: "check" }, box, " " + caption);
};

export function dataTool(editor: Editor, coord: (n: number) => number) {
  const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
  let describe: Describe | null = null;
  const load = async () => (describe ??= await editor.api.get<Describe>("/data/tables"));
  const chosen = (kind: string): Item | null => { const items = editor.chosen(); return items.length === 1 && items[0]!.kind === kind ? items[0]! : null; };
  const frame = (w: number, hh: number) => {
    const { width, height } = editor.model.scene.canvas;
    return { x: coord((width - w) / 2), y: coord((height - hh) / 2), width: coord(w), height: coord(hh) };
  };
  const preview = (id: string): { host: HTMLElement; show: (items: DrawItem[] | null, note: string, w: number, h: number) => void } => {
    const host = h("div", { class: "data-preview", id, attrs: { role: "img", "aria-label": "Preview" } });
    return { host, show(items, note, w, hh) {
      if (!items) { host.replaceChildren(h("p", { class: "muted", text: note })); return; }
      const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      svg.setAttribute("viewBox", `0 0 ${w} ${hh}`);
      svg.setAttribute("class", "data-preview-svg");
      svg.append(drawn({ id: "preview", kind: "chart", bounds: { x: 0, y: 0, width: w, height: hh }, style: {}, payload: {}, drawing: items, accessibility: { alt_text: note },
        transform: { rotation: 0, skew_x: 0, skew_y: 0, scale_x: 1, scale_y: 1 } } as Command));
      host.replaceChildren(svg);
      host.setAttribute("aria-label", note);
    } };
  };
  const later = (run: () => void, ms = 160) => { let t = 0; return () => { clearTimeout(t); t = window.setTimeout(run, ms); }; };

  /* ------------------------------------------------------------------ charts */
  async function chartDialog(existing?: Item): Promise<void> {
    await editor.edit();
    const info = await load();
    const payload: any = existing ? structuredClone(existing.payload) : { chart_type: "column" };
    const grid: Grid = existing ? chartGrid(payload) : [["", "Series 1", "Series 2"], ["Q1", "4", "3"], ["Q2", "6", "4"], ["Q3", "5", "6"], ["Q4", "8", "7"]];
    let source = payload.data_source ?? null;
    const w = existing ? existing.bounds.width : 460, hh = existing ? existing.bounds.height : 300;
    const pic = preview("chartPreview");
    const nf = payload.number_format ?? {}, axes = payload.axes ?? {};
    const kind = select("chartKind", info.charts.map((c) => [c, label(c)] as [string, string]), payload.chart_type ?? "column");
    const grouping = select("chartGrouping", [["grouped", "Side by side"], ["stacked", "Stacked"], ["percent", "Stacked to 100%"]], payload.grouping ?? "grouped");
    const legend = select("chartLegend", [["auto", "Automatic"], ["bottom", "Bottom"], ["top", "Top"], ["right", "Right"], ["none", "None"]], payload.legend ?? "auto");
    const title = text("chartTitle", payload.title);
    const labels = check("chartLabels", !!payload.labels, "Show values on the chart");
    const smooth = check("chartSmooth", !!payload.smooth, "Smooth lines");
    const hole = number("chartHole", payload.hole ?? "", { min: 0.2, max: 0.9 });
    const decimals = number("chartDecimals", nf.decimals ?? "", { min: 0, max: 6, step: 1 });
    const prefix = text("chartPrefix", nf.prefix, 8), suffix = text("chartSuffix", nf.suffix, 8);
    const percent = check("chartPercent", !!nf.percent, "Values are shares (0.25 shows as 25%)");
    const xTitle = text("chartXTitle", axes.x_title), yTitle = text("chartYTitle", axes.y_title);
    const yMin = number("chartYMin", axes.y_min ?? ""), yMax = number("chartYMax", axes.y_max ?? "");
    const gridLines = check("chartGridLines", axes.grid !== false, "Grid lines");
    const alt = text("chartAlt", payload.alt_summary, 600);
    const status = h("p", { class: "muted", attrs: { role: "status", "aria-live": "polite" } });
    const sourceLine = h("p", { class: "muted", id: "chartSource" });
    const showSource = () => { sourceLine.textContent = source ? `Data from ${source.name} (${source.format.toUpperCase()}, ${source.rows} rows), a copy kept in this presentation. Choose Refresh to read the file again.` : "Typed or pasted in."; };
    showSource();

    const options = (): any => {
      const out: any = { chart_type: kind.value, grouping: grouping.value, legend: legend.value };
      out.title = title.value.trim() || null;
      out.labels = boxOf(labels).checked;
      out.smooth = boxOf(smooth).checked;
      out.hole = hole.value === "" ? null : Number(hole.value);
      const numberFormat: any = {};
      if (decimals.value !== "") numberFormat.decimals = Number(decimals.value);
      if (prefix.value) numberFormat.prefix = prefix.value;
      if (suffix.value) numberFormat.suffix = suffix.value;
      if (boxOf(percent).checked) numberFormat.percent = true;
      out.number_format = Object.keys(numberFormat).length ? numberFormat : null;
      const a: any = {};
      if (xTitle.value.trim()) a.x_title = xTitle.value.trim();
      if (yTitle.value.trim()) a.y_title = yTitle.value.trim();
      if (yMin.value !== "") a.y_min = Number(yMin.value);
      if (yMax.value !== "") a.y_max = Number(yMax.value);
      if (!boxOf(gridLines).checked) a.grid = false;
      out.axes = Object.keys(a).length ? a : null;
      out.alt_summary = alt.value.trim() || null;
      out.data_source = source;
      return out;
    };
    const refresh = later(async () => {
      const o = options();
      const clean = Object.fromEntries(Object.entries(o).filter(([, v]) => v !== null));
      try {
        const out = await editor.api.post<{ items: DrawItem[]; summary: string }>("/data/preview", { kind: "chart", payload: { ...payload, ...clean }, grid, width: w, height: hh });
        pic.show(out.items, out.summary, w, hh);
        status.textContent = "";
      } catch (e) {
        pic.show(null, "The chart cannot be drawn yet.", w, hh);
        status.textContent = e instanceof Error ? e.message : "The data is not valid yet.";
      }
    });
    const editorGrid = gridEditor(grid, { onChange: refresh, label: "Chart data" });
    const rowsGroup = h("div", { class: "field-row" },
      ...[["Add row", editorGrid.addRow], ["Add column", editorGrid.addColumn], ["Remove row", editorGrid.removeRow], ["Remove column", editorGrid.removeColumn]].map(([t, run]) =>
        h("button", { type: "button", class: "btn small", text: t as string, on: { click: run as () => void } })));
    const pick = async (refreshing: boolean) => {
      const input = h("input", { type: "file", attrs: { accept: ".csv,.tsv,.txt,.json,.yaml,.yml,.xlsx" } }) as HTMLInputElement;
      input.addEventListener("change", async () => {
        const file = input.files?.[0];
        if (!file) return;
        try {
          const got = await editor.api.upload<Imported>("/data/import" + queryString({ name: file.name, ...(existing && refreshing ? { slide: editor.model.slide.id, element: existing.id } : {}) }), file);
          if (refreshing && got.same) { status.textContent = "That file is the same as the copy already in this presentation."; return; }
          if (refreshing && got.compare) {
            const c = got.compare, parts = [`${c.changed} ${c.changed === 1 ? "cell changes" : "cells change"}`, c.rows_added ? `${c.rows_added} rows added` : "", c.rows_removed ? `${c.rows_removed} rows removed` : "",
              c.columns_added ? `${c.columns_added} columns added` : "", c.columns_removed ? `${c.columns_removed} columns removed` : ""].filter(Boolean);
            if (!window.confirm(`Refresh from ${file.name}? ${parts.join(", ")}. You can undo it afterwards.`)) return;
          }
          grid.splice(0, grid.length, ...got.rows.map((r) => r.map(String)));
          const wide = Math.max(...grid.map((r) => r.length));
          for (const r of grid) while (r.length < wide) r.push("");
          source = { ...got.source, imported_at: new Date().toISOString() };
          editorGrid.draw();
          showSource();
          refresh();
        } catch (e) { status.textContent = e instanceof Error ? e.message : "That file could not be read."; }
      });
      input.click();
    };
    const importers = h("div", { class: "field-row" },
      h("button", { type: "button", class: "btn small", id: "chartImport", text: "Import file…", attrs: { title: "CSV, TSV, JSON, YAML or a spreadsheet (.xlsx)" }, on: { click: () => void pick(false) } }),
      existing ? h("button", { type: "button", class: "btn small", id: "chartRefresh", text: "Refresh from file…", on: { click: () => void pick(true) } }) : null);
    kind.addEventListener("change", () => { refresh(); toggles(); });
    const toggles = () => {
      const t = kind.value;
      const plain = ["pie", "donut", "radar", "heatmap"].includes(t);
      grouping.closest<HTMLElement>(".field")!.hidden = !["column", "bar", "area"].includes(t);
      smooth.hidden = !["line", "area"].includes(t);
      hole.closest<HTMLElement>(".field")!.hidden = t !== "donut";
      for (const node of [xTitle, yTitle, yMin, yMax]) node.closest<HTMLElement>(".field")!.hidden = plain;
      gridLines.hidden = plain;
    };
    for (const node of [grouping, legend, title, hole, decimals, prefix, suffix, xTitle, yTitle, yMin, yMax, alt]) node.addEventListener("input", refresh);
    for (const node of [labels, smooth, percent, gridLines]) boxOf(node).addEventListener("change", refresh);
    const body = h("div", { class: "data-dialog" },
      h("div", { class: "data-left" }, field("Chart type", kind), importers, sourceLine, h("div", { class: "data-scroll" }, editorGrid.table), rowsGroup,
        h("p", { class: "muted", text: "Top row: series names. First column: categories (scatter: x values). Paste cells from a spreadsheet to fill the grid." })),
      h("div", { class: "data-right" }, pic.host, status,
        h("details", { class: "rsec", open: true }, h("summary", { text: "Chart options" }),
          field("Title", title), field("Grouping", grouping), field("Legend", legend), labels, smooth, field("Hole size (0.2–0.9)", hole),
          h("div", { class: "field-row" }, field("Decimals", decimals), field("Prefix", prefix), field("Suffix", suffix)), percent,
          field("Horizontal axis title", xTitle), field("Vertical axis title", yTitle), h("div", { class: "field-row" }, field("Lowest value", yMin), field("Highest value", yMax)), gridLines,
          field("Description for screen readers", alt, "Leave empty to describe the chart from its data."))));
    toggles();
    refresh();
    const dialog = openDialog<true>({ title: existing ? "Chart data and options" : "Insert a chart", size: "wide", body, focus: () => kind,
      actions: [{ label: existing ? "Apply" : "Insert chart", kind: "primary", run: async (): Promise<true> => {
        const o = options();
        const clean = Object.fromEntries(Object.entries(o).filter(([k, v]) => v !== null || existing));
        if (existing) await editor.edit([{ op: "set_chart", element_id: existing.id, grid, ...clean }]);
        else { const id = crypto.randomUUID(); await editor.edit([{ op: "insert_chart", slide_id: editor.model.slide.id, element_id: id, bounds: frame(w, hh), grid, ...clean }], {}, [id]); }
        return true;
      } }] });
    await dialog.result;
  }

  /* ------------------------------------------------------------------ tables */
  let tableDialogOpen = false;
  async function tableDialog(): Promise<void> {
    await editor.edit();
    const existing = chosen("table");
    if (!existing) return insertTable();
    if (tableDialogOpen) return;
    tableDialogOpen = true;
    const id = existing.id;
    const current = (): Item | undefined => editor.model.slide.elements.find((e) => e.id === id);
    let range: [number, number, number, number] = [0, 0, 0, 0];
    let extend = false;
    const gridBox = h("div", { class: "data-scroll table-edit" });
    const status = h("p", { class: "muted", attrs: { role: "status", "aria-live": "polite" } });
    const run = async (op: Record<string, unknown>) => {
      try { await editor.edit([{ op: "edit_table", element_id: id, ...op }]); }
      catch (e) { editor.message(e instanceof Error ? e.message : "That could not be done.", true); }
      // The editor reports a refused edit in its status line, which a dialog covers: say it here too.
      const bar = $("status");
      status.textContent = bar.classList.contains("error") ? bar.textContent ?? "" : "";
      paint();
    };
    const cellText = (v: any): string => (typeof v === "object" ? v?.text ?? "" : String(v ?? ""));
    const paint = () => {
      const item = current();
      if (!item) return;
      const rows: any[][] = item.payload.rows;
      const table = h("table", { class: "data-grid table-grid", attrs: { "aria-label": "Table cells" } }) as HTMLTableElement;
      const head = item.payload.header_rows ?? 0;
      rows.forEach((row, r) => {
        const tr = table.insertRow();
        row.forEach((raw, c) => {
          if (typeof raw === "object" && raw?.covered) return;
          const span = typeof raw === "object" ? raw : {};
          const td = h(r < head ? "th" : "td", { attrs: { rowspan: span.rowspan > 1 ? span.rowspan : null, colspan: span.colspan > 1 ? span.colspan : null, "data-r": r, "data-c": c } }) as HTMLTableCellElement;
          const input = h("input", { type: "text", class: "data-cell", attrs: { "aria-label": `Row ${r + 1}, column ${c + 1}`, "data-r": r, "data-c": c, autocomplete: "off" } }) as HTMLInputElement;
          input.value = cellText(raw);
          const inside = r >= range[0] && r <= range[2] && c >= range[1] && c <= range[3];
          td.classList.toggle("picked", inside);
          input.addEventListener("pointerdown", (e) => { extend = e.shiftKey; });
          input.addEventListener("focus", () => { if (!extend) { range = [r, c, r + ((span.rowspan ?? 1) - 1), c + ((span.colspan ?? 1) - 1)]; mark(); } });
          input.addEventListener("click", () => {
            if (extend) { range = [Math.min(range[0], r), Math.min(range[1], c), Math.max(range[2], r), Math.max(range[3], c)]; mark(); }
            extend = false;
          });
          input.addEventListener("change", () => void run({ action: "set_cells", at: [r, c], values: [[input.value]] }));
          input.addEventListener("keydown", (e) => {
            if (e.key === "Enter") { e.stopPropagation(); e.preventDefault(); (table.querySelector<HTMLInputElement>(`input[data-r="${r + 1}"][data-c="${c}"]`))?.focus(); }
          });
          input.addEventListener("paste", (e) => {
            const pasted = e.clipboardData?.getData("text/plain") ?? "";
            if (!/[\t\n]/.test(pasted.trim())) return;
            e.preventDefault();
            void run({ action: "set_cells", at: [r, c], values: fromClipboard(pasted), grow: true });
          });
          td.append(input);
          tr.append(td);
        });
      });
      gridBox.replaceChildren(table);
      const merged = rows[range[0]]?.[range[1]];
      split.disabled = !(merged && typeof merged === "object" && (merged.rowspan > 1 || merged.colspan > 1));
      style.value = item.payload.style ?? "grid";
      headRows.value = String(item.payload.header_rows ?? 0);
      headCols.value = String(item.payload.header_cols ?? 0);
      size.value = String(item.payload.font_size ?? 16);
      const fw: number[] | undefined = item.payload.col_widths, fh: number[] | undefined = item.payload.row_heights;
      (colWidth.querySelector("input") as HTMLInputElement).value = String(Math.round(item.bounds.width * (fw?.[range[1]] ?? 1 / rows[0].length)));
      (rowHeight.querySelector("input") as HTMLInputElement).value = String(Math.round(item.bounds.height * (fh?.[range[0]] ?? 1 / rows.length)));
    };
    const mark = () => gridBox.querySelectorAll<HTMLElement>("[data-r]").forEach((td) => {
      if (td.tagName === "INPUT") return;
      const r = Number(td.dataset.r), c = Number(td.dataset.c);
      td.classList.toggle("picked", r >= range[0] && r <= range[2] && c >= range[1] && c <= range[3]);
    });
    const button = (id: string, text: string, click: () => void, title?: string) => h("button", { type: "button", class: "btn small", id, text, attrs: { title }, on: { click } });
    const format = (style: Record<string, unknown>) => run({ action: "format", range, style });
    const toggle = (key: "bold" | "italic" | "underline") => () => {
      const raw = current()!.payload.rows[range[0]]![range[1]];
      format({ [key]: !(typeof raw === "object" && raw?.[key]) });
    };
    const colour = (id: string, caption: string, key: string) => {
      const input = h("input", { type: "color", id, attrs: { "aria-label": caption } }) as HTMLInputElement;
      input.value = key === "fill" ? "#fff2c2" : "#1d2733";
      input.addEventListener("change", () => void format({ [key]: input.value }));
      return h("label", { class: "check" }, caption + " ", input);
    };
    const style = select("tblStyle", (describe ?? await load()).table_styles.map((t) => [t, label(t)] as [string, string]), "grid");
    style.addEventListener("change", () => void run({ action: "set_style", style: style.value }));
    const headRows = number("tblHeadRows", 0, { min: 0, step: 1 }), headCols = number("tblHeadCols", 0, { min: 0, step: 1 }), size = number("tblSize", 16, { min: 6, max: 96, step: 1 });
    headRows.addEventListener("change", () => void run({ action: "set_style", header_rows: Number(headRows.value) }));
    headCols.addEventListener("change", () => void run({ action: "set_style", header_cols: Number(headCols.value) }));
    size.addEventListener("change", () => void run({ action: "set_style", font_size: Number(size.value) }));
    const sizeInput = (id: string, caption: string, axis: "col" | "row") => {
      const input = number(id, "", { min: 4, step: 1 });
      input.addEventListener("change", () => {
        const item = current()!, count = axis === "col" ? item.payload.rows[0].length : item.payload.rows.length;
        const key = axis === "col" ? "col_widths" : "row_heights", total = axis === "col" ? item.bounds.width : item.bounds.height;
        const now: number[] = item.payload[key] ?? Array.from({ length: count }, () => 1 / count);
        const at = axis === "col" ? range[1] : range[0], v = Number(input.value);
        if (!(v >= 4) || v >= total) { editor.message(`A ${axis === "col" ? "column" : "row"} is at least 4 pt and narrower than the table.`, true); status.textContent = $("status").textContent ?? ""; return; }
        const rest = now.reduce((a, x, i) => a + (i === at ? 0 : x), 0) || 1, share = v / total;
        void run({ action: "resize", [key]: now.map((x, i) => (i === at ? share : (x / rest) * (1 - share))) });
      });
      return field(caption, input);
    };
    const colWidth = sizeInput("tblColW", "Column width (pt)", "col"), rowHeight = sizeInput("tblRowH", "Row height (pt)", "row");
    const copy = button("tblCopy", "Copy cells", async () => {
      const rows: any[][] = current()!.payload.rows;
      const tsv = rows.slice(range[0], range[2] + 1).map((r) => r.slice(range[1], range[3] + 1).map(cellText).join("\t")).join("\n");
      try { await navigator.clipboard.writeText(tsv); status.textContent = "Copied. Paste into a spreadsheet or into another table."; }
      catch { status.textContent = "The browser did not allow copying. Select the cells and press Ctrl+C."; }
    }, "Copy the picked cells as spreadsheet text");
    const split = button("tblSplit", "Split cell", () => void run({ action: "split", at: [range[0], range[1]] }));
    const body = h("div", { class: "table-dialog" },
      h("div", { class: "field-row table-bar", attrs: { role: "toolbar", "aria-label": "Table tools" } },
        button("tblRowAbove", "Row above", () => void run({ action: "insert_rows", at: range[0] })), button("tblRowBelow", "Row below", () => void run({ action: "insert_rows", at: range[2] + 1 })),
        button("tblColLeft", "Column left", () => void run({ action: "insert_cols", at: range[1] })), button("tblColRight", "Column right", () => void run({ action: "insert_cols", at: range[3] + 1 })),
        button("tblDelRow", "Delete row", () => void run({ action: "delete_rows", first: range[0], last: range[2] })), button("tblDelCol", "Delete column", () => void run({ action: "delete_cols", first: range[1], last: range[3] })),
        button("tblMerge", "Merge cells", () => void run({ action: "merge", range }), "Pick cells with Shift+click, then merge"), split),
      h("div", { class: "field-row table-bar", attrs: { role: "toolbar", "aria-label": "Cell formatting" } },
        button("tblBold", "Bold", toggle("bold")), button("tblItalic", "Italic", toggle("italic")), button("tblUnderline", "Underline", toggle("underline")),
        button("tblLeft", "Left", () => void format({ align: "left" })), button("tblCenter", "Centre", () => void format({ align: "center" })), button("tblRight", "Right", () => void format({ align: "right" })),
        colour("tblFill", "Fill", "fill"), colour("tblColor", "Text", "color"), button("tblClear", "Clear formatting", () => void format({ bold: null, italic: null, underline: null, align: null, valign: null, fill: null, color: null, size: null }))),
      h("div", { class: "field-row" }, field("Style", style), field("Header rows", headRows), field("Header columns", headCols), field("Text size", size),
        button("tblFit", "Fit to slide", () => void run({ action: "fit_to_slide" })), colWidth, rowHeight,
        button("tblEven", "Even out", () => void run({ action: "resize", col_widths: null, row_heights: null }), "Give every column and row the same size"), copy),
      gridBox, status,
      h("p", { class: "muted", text: "Click a cell to type. Shift+click picks a range. Paste cells from a spreadsheet to fill from the cell you are in." }));
    paint();
    const dialog = openDialog<true>({ title: "Edit table", size: "wide", body, noCancel: true, actions: [{ label: "Done", kind: "primary", run: () => true }] });
    await dialog.result;
    tableDialogOpen = false;
  }

  async function insertTable(): Promise<void> {
    await editor.edit();
    const rows = number("newRows", 4, { min: 1, max: 200, step: 1 }), cols = number("newCols", 3, { min: 1, max: 50, step: 1 });
    const styleSelect = select("newStyle", (await load()).table_styles.map((t) => [t, label(t)] as [string, string]), "grid");
    const dialog = openDialog<true>({ title: "Insert a table", size: "narrow", body: [field("Rows", rows), field("Columns", cols), field("Style", styleSelect)],
      actions: [{ label: "Insert table", kind: "primary", run: async (): Promise<true> => {
        const r = Number(rows.value), c = Number(cols.value);
        if (!Number.isInteger(r) || !Number.isInteger(c) || r < 1 || c < 1 || r > 200 || c > 50) throw Error("A table has 1 to 200 rows and 1 to 50 columns.");
        const id = crypto.randomUUID();
        await editor.edit([{ op: "insert_table", slide_id: editor.model.slide.id, element_id: id, bounds: frame(Math.min(640, 120 * c), Math.min(380, 44 * r)), rows: r, columns: c, table_style: styleSelect.value }], {}, [id]);
        return true;
      } }] });
    await dialog.result;
  }

  /* ------------------------------------------------------------------ diagrams */
  async function diagramDialog(existing?: Item): Promise<void> {
    await editor.edit();
    const info = await load();
    const payload: any = existing ? structuredClone(existing.payload) : { layout: "process", nodes: [], edges: [] };
    const outlineOf = (): [string, string] => {
      const nodes: any[] = payload.nodes;
      const kids = new Map<string | null, any[]>();
      for (const n of nodes) kids.set(n.parent ?? null, [...(kids.get(n.parent ?? null) ?? []), n]);
      const lines: string[] = [];
      const walk = (parent: string | null, depth: number) => { for (const n of kids.get(parent) ?? []) { lines.push("  ".repeat(depth) + n.text); walk(n.id, depth + 1); } };
      if (payload.layout === "hierarchy") walk(null, 0); else nodes.forEach((n) => lines.push(n.text));
      const by = Object.fromEntries(nodes.map((n) => [n.id, n.text]));
      return [lines.join("\n"), (payload.edges as any[]).map((e) => `${by[e.from]} -> ${by[e.to]}${e.label ? " : " + e.label : ""}`).join("\n")];
    };
    const [o0, l0] = existing ? outlineOf() : ["Plan\nBuild\nTest\nRelease", ""];
    const layout = select("diagramLayout", info.diagrams.map((d) => [d, label(d)] as [string, string]), payload.layout ?? "process");
    const outline = h("textarea", { id: "diagramOutline", attrs: { rows: 9, "aria-label": "Diagram text", spellcheck: "false" } }) as HTMLTextAreaElement;
    outline.value = o0;
    const links = h("textarea", { id: "diagramLinks", attrs: { rows: 3, "aria-label": "Links", spellcheck: "false", placeholder: "Release -> Plan : feedback" } }) as HTMLTextAreaElement;
    links.value = l0;
    const pic = preview("diagramPreview"), status = h("p", { class: "muted", attrs: { role: "status", "aria-live": "polite" } });
    const w = existing ? existing.bounds.width : 460, hh = existing ? existing.bounds.height : 280;
    const refresh = later(async () => {
      try {
        const out = await editor.api.post<{ items: DrawItem[]; summary: string }>("/data/preview", { kind: "diagram", payload: { ...payload, layout: layout.value }, outline: outline.value, links: links.value, width: w, height: hh });
        pic.show(out.items, out.summary, w, hh); status.textContent = "";
      } catch (e) { pic.show(null, "The diagram cannot be drawn yet.", w, hh); status.textContent = e instanceof Error ? e.message : "Check the text."; }
    });
    const hint = () => { outline.placeholder = layout.value === "hierarchy" ? "Boss\n  Report\n  Report" : "One line per step"; };
    layout.addEventListener("change", () => { hint(); refresh(); });
    outline.addEventListener("input", refresh); links.addEventListener("input", refresh);
    hint(); refresh();
    const body = h("div", { class: "data-dialog" },
      h("div", { class: "data-left" }, field("Arrangement", layout),
        field("Text", outline, "One line per box. In a hierarchy, indent a line two spaces to put it under the line above."),
        field("Links (optional)", links, "One per line: First -> Second : label")),
      h("div", { class: "data-right" }, pic.host, status));
    const dialog = openDialog<true>({ title: existing ? "Edit diagram" : "Insert a diagram", size: "wide", body, focus: () => layout,
      actions: [{ label: existing ? "Apply" : "Insert diagram", kind: "primary", run: async (): Promise<true> => {
        if (existing) await editor.edit([{ op: "set_diagram", element_id: existing.id, layout: layout.value, outline: outline.value, links: links.value }]);
        else { const id = crypto.randomUUID(); await editor.edit([{ op: "insert_diagram", slide_id: editor.model.slide.id, element_id: id, layout: layout.value, outline: outline.value, links: links.value, bounds: frame(w, hh) }], {}, [id]); }
        return true;
      } }] });
    await dialog.result;
  }

  /* ------------------------------------------------------------------ connectors */
  /** Choose two objects, in turn: the line joins the sides that face each other. */
  let joining: { first: string | null } | null = null;
  function facing(a: Item, b: Item): [string, string] {
    const ca = { x: a.bounds.x + a.bounds.width / 2, y: a.bounds.y + a.bounds.height / 2 }, cb = { x: b.bounds.x + b.bounds.width / 2, y: b.bounds.y + b.bounds.height / 2 };
    const dx = cb.x - ca.x, dy = cb.y - ca.y;
    return Math.abs(dx) >= Math.abs(dy) ? (dx >= 0 ? ["right", "left"] : ["left", "right"]) : (dy >= 0 ? ["bottom", "top"] : ["top", "bottom"]);
  }
  function startJoining(): void {
    const picked = editor.chosen().filter((i) => i.kind !== "connector");
    if (picked.length === 2) return void connect(picked[0]!, picked[1]!);
    joining = { first: null };
    $("connectorHint").hidden = false;
    $("connectorHint").textContent = "Click the first object, then the second. Esc cancels.";
    $("connectTool").setAttribute("aria-pressed", "true");
  }
  function stopJoining(): void {
    joining = null;
    $("connectorHint").hidden = true;
    $("connectTool").setAttribute("aria-pressed", "false");
  }
  async function connect(a: Item, b: Item): Promise<void> {
    const [from, to] = facing(a, b), id = crypto.randomUUID();
    await editor.edit([{ op: "insert_connector", slide_id: editor.model.slide.id, element_id: id, start: { element_id: a.id, anchor: from }, end: { element_id: b.id, anchor: to }, route: "orthogonal" }], {}, [id]);
  }
  // Capture phase, so the click that picks an object does not also select or drag it.
  window.addEventListener("pointerdown", (e) => {
    if (!joining || e.button !== 0) return;
    const node = (e.target as Element).closest?.("[data-object]");
    const id = node?.getAttribute("data-object");
    const item = id ? editor.model.slide.elements.find((x) => x.id === id) : undefined;
    if (!item) return;
    e.preventDefault(); e.stopImmediatePropagation();
    if (item.kind === "connector") return;
    window.addEventListener("click", (c) => { c.stopImmediatePropagation(); c.preventDefault(); }, { capture: true, once: true });
    if (!joining.first) { joining.first = item.id; $("connectorHint").textContent = "Now click the object to join it to. Esc cancels."; return; }
    if (joining.first === item.id) return;
    const first = editor.model.slide.elements.find((x) => x.id === joining!.first);
    stopJoining();
    if (first) void connect(first, item);
  }, true);
  window.addEventListener("keydown", (e) => { if (joining && e.key === "Escape") { e.stopPropagation(); stopJoining(); } }, true);

  /* ------------------------------------------------------------------ the object panel */
  let shown = "";
  async function panel(): Promise<void> {
    const item = editor.chosen().length === 1 ? editor.chosen()[0]! : null;
    const kinds = ["chart", "table", "diagram", "connector"];
    const key = item && kinds.includes(item.kind) ? item.id + ":" + JSON.stringify(item.payload) + ":" + item.locked : "";
    for (const [id, kind] of [["editChart", "chart"], ["editTable", "table"], ["editDiagram", "diagram"]] as const) ($(id) as HTMLButtonElement).disabled = !item || item.kind !== kind || item.locked;
    $("connectorForm").hidden = !(item && item.kind === "connector");
    $("dataRow").hidden = !key;
    if (key === shown) return;
    shown = key;
    const box = $("dataSummary");
    box.replaceChildren();
    if (!item || !key) return;
    if (item.kind === "connector") return connectorForm(item);
    const text = item.kind === "table" ? `${item.payload.rows.length} rows × ${item.payload.rows[0].length} columns` : item.accessibility.alt_text || item.kind;
    if (item.kind === "chart") box.append(h("button", { type: "button", class: "btn small", id: "chartTable", text: "View data as a table", on: { click: () => viewTable(item) } }));
    box.append(h("p", { class: "muted", text }), h("button", { type: "button", class: "btn small", id: "dataEdit", text: item.kind === "table" ? "Edit table…" : item.kind === "chart" ? "Chart data and options…" : "Edit diagram…",
      on: { click: () => void (item.kind === "chart" ? chartDialog(item) : item.kind === "table" ? tableDialog() : diagramDialog(item)) } }));
  }
  /** The chart's numbers as a real table: the same data a screen reader gets with the picture. */
  function viewTable(item: Item): void {
    const command = editor.model.scene.commands.find((c) => c.id === item.id);
    const rows = command?.data_table ?? [];
    const table = h("table", { class: "data-grid", attrs: { "aria-label": "Chart data" } },
      ...rows.map((row, r) => h("tr", {}, ...row.map((value, c) => h(r === 0 || c === 0 ? "th" : "td", { text: value, attrs: { scope: r === 0 ? "col" : c === 0 ? "row" : null } })))));
    openDialog<true>({ title: "Chart data", size: "wide", noCancel: true, body: h("div", { class: "data-scroll" }, table), actions: [{ label: "Close", run: () => true }] });
  }
  async function connectorForm(item: Item): Promise<void> {
    const info = await load();
    const form = $("connectorForm");
    const p = item.payload;
    const objects = editor.model.slide.elements.filter((e) => e.kind !== "connector" && e.kind !== "group");
    const set = (patch: Record<string, unknown>) => void editor.edit([{ op: "set_connector", element_id: item.id, ...patch }]);
    const route = select("connRoute", info.routes.map((r) => [r, r[0]!.toUpperCase() + r.slice(1)] as [string, string]), p.route ?? "straight");
    route.addEventListener("change", () => set({ route: route.value }));
    const end = (name: "start" | "end") => {
      const e = p[name];
      const target = select("conn" + name, [["", "Free point"], ...objects.map((o) => [o.id, o.name || o.kind] as [string, string])], e.element_id ?? "");
      const anchor = select("connAnchor" + name, info.anchors.map((a) => [a, ANCHOR_LABEL[a] ?? a] as [string, string]), e.anchor ?? "center");
      anchor.disabled = !e.element_id;
      target.addEventListener("change", () => {
        if (!target.value) return set({ [name]: { x: item.bounds.x + (name === "end" ? item.bounds.width : 0), y: item.bounds.y + (name === "end" ? item.bounds.height : 0) } });
        set({ [name]: { element_id: target.value, anchor: anchor.value } });
      });
      anchor.addEventListener("change", () => set({ [name]: { element_id: target.value, anchor: anchor.value } }));
      return [field(name === "start" ? "Starts at" : "Ends at", target), field("Side", anchor)];
    };
    const arrowEnd = check("connArrowEnd", p.arrow_end !== false, "Arrow at the end"), arrowStart = check("connArrowStart", !!p.arrow_start, "Arrow at the start");
    arrowEnd.querySelector("input")!.addEventListener("change", (ev) => set({ arrow_end: (ev.target as HTMLInputElement).checked }));
    arrowStart.querySelector("input")!.addEventListener("change", (ev) => set({ arrow_start: (ev.target as HTMLInputElement).checked }));
    const caption = text("connLabel", p.label, 120);
    caption.addEventListener("change", () => set({ label: caption.value.trim() || null }));
    form.replaceChildren(field("Route", route), ...end("start"), ...end("end"), arrowStart, arrowEnd, field("Label", caption));
  }

  $("insertChart").addEventListener("click", () => void chartDialog());
  $("editChart").addEventListener("click", () => { const c = chosen("chart"); if (c) void chartDialog(c); });
  $("insertTable").addEventListener("click", () => void insertTable());
  $("editTable").addEventListener("click", () => void tableDialog());
  $("insertDiagram").addEventListener("click", () => void diagramDialog());
  $("editDiagram").addEventListener("click", () => { const d = chosen("diagram"); if (d) void diagramDialog(d); });
  $("connectTool").addEventListener("click", () => (joining ? stopJoining() : startJoining()));
  return { panel, chartDialog, tableDialog, diagramDialog, startJoining, insertTable };
}
