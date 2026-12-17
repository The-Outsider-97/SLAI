/** Objects & Layers: the slide's objects as a stack, front first, with their groups, from one panel.
 *  Reordering, moving into a group and the switches are ordinary operations (`place_elements`, `set_parent`, `update_element`), so each is one
 *  undoable revision that keeps every object's identity. Groups are one level deep (see spt_layers.py), and the panel says so rather than pretend.
 *  Eye = shown on the slide in the show; the pencil = hidden only while editing. Template art is listed apart, read-only. */
import { glyph, h, openMenu, promptDialog } from "./kit.js";
import type { Editor, Item, Op } from "./types.js";

interface Entry { id: string; group: boolean; name: string; items: Item[]; z: number; order: number }
type Zone = "above" | "below" | "into";

const textOf = (o: Item): string => (o.payload?.paragraphs ? o.payload.paragraphs.map((p: any) => (p.runs ?? []).map((r: any) => r.text ?? "").join("")).join(" ") : "");
const label = (o: Item): string => o.name || o.kind;
const KIND: Record<string, string> = { text: "T", shape: "◻", image: "▣", table: "▦", chart: "▤", diagram: "◇", connector: "↔", sdrw: "✎", sldc: "▥", sgeo: "◍", equation: "∑" };

export function layersPanel(editor: Editor, tree: HTMLElement, controls: { search: HTMLInputElement; isolate: HTMLButtonElement; note: HTMLElement }, onSelect: (ids: string[]) => void) {
  const collapsed = new Set<string>();
  let isolating = false, focused = "", anchor = "", dragging: string[] = [], draggingGroup: string | null = null;

  const slide = () => editor.model.slide;
  const byId = (id: string) => slide().elements.find((o) => o.id === id);
  const z = (o: Item) => o.z_index ?? 0;

  /** The top level of the stack: loose objects and groups, front first. */
  function entries(): Entry[] {
    // Equal levels stack in list order, the later one in front: the same rule the server and the renderer use.
    const groups = new Map<string, Entry>(), out: Entry[] = [];
    slide().elements.forEach((o, index) => {
      if (o.group) {
        const g = groups.get(o.group) ?? { id: o.group, group: true, name: o.groupName || "Group", items: [], z: -1e9, order: -1 };
        g.items.push(o); g.z = Math.max(g.z, z(o)); g.order = Math.max(g.order, index); groups.set(o.group, g);
        if (!out.includes(g)) out.push(g);
      } else out.push({ id: o.id, group: false, name: label(o), items: [o], z: z(o), order: index });
    });
    const order = new Map(slide().elements.map((o, i) => [o.id, i]));
    out.forEach((g) => g.items.sort((a, b) => z(b) - z(a) || order.get(b.id)! - order.get(a.id)!));
    return out.sort((a, b) => b.z - a.z || b.order - a.order);
  }

  const idsOf = (entry: Entry): string[] => entry.items.map((o) => o.id);
  /** What a click on a row stands for: the object, or the members of a group. */
  const clickIds = (id: string): string[] => { const g = entries().find((e) => e.group && e.id === id); return g ? idsOf(g) : [id]; };
  const rowIds = (): string[] => [...tree.querySelectorAll<HTMLElement>("[data-row]")].map((r) => r.dataset["row"]!);

  function describe(o: Item): string {
    const words = textOf(o).trim() || o.accessibility?.alt_text || "";
    return words ? " · " + words.slice(0, 40) : "";
  }

  function button(text: string, name: string, pressed: boolean | undefined, run: () => void, extra = ""): HTMLButtonElement {
    return h("button", { class: "layer-btn" + extra, type: "button", text, attrs: { "aria-label": name, title: name, "aria-pressed": pressed === undefined ? undefined : String(pressed) },
      on: { click: (e) => { e.stopPropagation(); run(); } } });
  }
  const toggleAll = (items: Item[], key: "visible" | "edit_hidden" | "locked", value: boolean): Promise<void> =>
    editor.edit(items.map((o) => ({ op: "update_element", element_id: o.id, updates: { [key]: value }, unlock: key === "locked" && !value }) as Op));

  async function rename(id: string, current: string, items: Item[], group: boolean): Promise<void> {
    const name = await promptDialog({ title: group ? "Rename group" : "Rename object", label: "Name", value: current, maxLength: 120, validate: (v) => (v.trim() ? null : "Give it a name.") });
    if (name && name.trim() !== current) await editor.edit([{ op: "update_element", element_id: group ? id : items[0]!.id, updates: { name: name.trim() }, unlock: items.every((o) => o.locked) && !group }]);
  }

  function menuFor(anchorEl: HTMLElement, entry: Entry, item: Item | null): void {
    const items = item ? [item] : entry.items, first = items[0]!;
    const place = (position: "above" | "below", where: "front" | "back") => {
      const own = item?.group ?? (item ? item.id : entry.id);
      const rest = entries().filter((e) => e.id !== own && !(e.items.length === 1 && e.items[0]!.id === own));
      const target = where === "front" ? rest[0] : rest[rest.length - 1];
      if (target) void editor.edit([{ op: "place_elements", slide_id: slide().id, element_ids: [item ? item.id : entry.id], target_id: target.id, position }]);
    };
    openMenu(anchorEl, [
      { label: "Rename…", icon: "edit", run: () => void rename(item ? item.id : entry.id, item ? label(item) : entry.name, items, !item) },
      { label: items.every((o) => o.edit_hidden) ? "Show while editing" : "Hide while editing", run: () => void toggleAll(items, "edit_hidden", !items.every((o) => o.edit_hidden)) },
      { label: "Isolate", run: () => { onSelect(items.map((o) => o.id)); setIsolating(true); } },
      "separator",
      { label: "Bring to front", run: () => place("above", "front") },
      { label: "Send to back", run: () => place("below", "back") },
      ...(first.group ? [{ label: "Take out of its group", disabled: !!entry.group && !item, run: () => void editor.edit([{ op: "set_parent", slide_id: slide().id, element_ids: items.map((o) => o.id), parent_id: null }]) } as const] : []),
    ], { label: "Object actions", align: "end" });
  }

  function row(entry: Entry, item: Item | null, depth: number): HTMLElement {
    const items = item ? [item] : entry.items, id = item ? item.id : entry.id;
    const selected = items.every((o) => editor.selection.has(o.id));
    const locked = items.every((o) => o.locked), shown = items.every((o) => o.visible !== false), editHidden = items.every((o) => o.edit_hidden);
    const open = !collapsed.has(entry.id);
    const node = h("div", { class: "layer-row" + (selected ? " selected" : "") + (editHidden ? " muted-edit" : "") + (shown ? "" : " off"), role: "treeitem", draggable: true,
      tabindex: focused === id || (!focused && depth === 0 && entry === entries()[0]) ? 0 : -1,
      attrs: { "data-row": id, "aria-level": depth + 1, "aria-selected": String(selected), "aria-expanded": !item && entry.group ? String(open) : undefined,
        "aria-label": `${item ? label(item) : entry.name}${locked ? ", locked" : ""}${shown ? "" : ", hidden on the slide"}${editHidden ? ", hidden while editing" : ""}` },
      css: { "padding-left": `${.4 + depth * 1.1}rem` } },
      !item && entry.group ? h("button", { class: "layer-btn", type: "button", attrs: { "aria-label": open ? "Collapse group" : "Expand group", tabindex: "-1" },
        on: { click: (e) => { e.stopPropagation(); if (open) collapsed.add(entry.id); else collapsed.delete(entry.id); render(); } } }, glyph(open ? "chevron-down" : "chevron-right")) : h("span", { class: "layer-gap" }),
      h("span", { class: "layer-kind", text: item ? KIND[item.kind] ?? "·" : "▸▸", attrs: { "aria-hidden": "true" } }),
      h("span", { class: "layer-name", text: (item ? label(item) : entry.name) + (item ? describe(item) : ` · ${entry.items.length} objects`) }),
      item?.placeholder ? h("span", { class: "layer-tag", text: "placeholder" }) : null,
      button(shown ? "Shown" : "Hidden", shown ? "Hide on the slide" : "Show on the slide", shown, () => void toggleAll(items, "visible", !shown), " eye"),
      button(editHidden ? "Muted" : "Edit", editHidden ? "Show while editing" : "Hide while editing", editHidden, () => void toggleAll(items, "edit_hidden", !editHidden), " pencil"),
      button(locked ? "Locked" : "Lock", locked ? "Unlock" : "Lock", locked, () => void toggleAll(items, "locked", !locked), " lock"),
      h("button", { class: "layer-btn", type: "button", attrs: { "aria-label": "More actions", title: "More actions", tabindex: "-1" }, on: { click: (e) => { e.stopPropagation(); menuFor(e.currentTarget as HTMLElement, entry, item); } } }, glyph("more")));
    node.addEventListener("click", (e) => {
      const ids = clickIds(id);
      focused = id;
      if (e.shiftKey && anchor) {
        const rows = rowIds(), a = rows.indexOf(anchor), b = rows.indexOf(id);
        onSelect([...new Set(rows.slice(Math.min(a, b), Math.max(a, b) + 1).flatMap(clickIds))]);
      } else if (e.ctrlKey || e.metaKey) {
        const now = new Set(editor.selection);
        const on = ids.every((i) => now.has(i));
        ids.forEach((i) => (on ? now.delete(i) : now.add(i)));
        onSelect([...now]); anchor = id;
      } else { onSelect(ids); anchor = id; }
    });
    node.addEventListener("dblclick", () => void rename(id, item ? label(item) : entry.name, items, !item));
    node.addEventListener("contextmenu", (e) => { e.preventDefault(); menuFor(node, entry, item); });
    node.addEventListener("dragstart", (e) => {
      draggingGroup = !item && entry.group ? entry.id : null;
      dragging = draggingGroup ? idsOf(entry) : editor.selection.has(items[0]!.id) ? [...editor.selection] : [id];
      e.dataTransfer?.setData("text/plain", id);
      if (e.dataTransfer) e.dataTransfer.effectAllowed = "move";
    });
    node.addEventListener("dragover", (e) => { if (!dragging.length) return; e.preventDefault(); mark(node, zoneOf(node, e, entry, item)); });
    node.addEventListener("dragleave", () => mark(node, null));
    node.addEventListener("drop", (e) => { e.preventDefault(); const zone = zoneOf(node, e, entry, item); mark(node, null); void drop(entry, item, zone); });
    node.addEventListener("dragend", () => { dragging = []; tree.querySelectorAll(".drop-above,.drop-below,.drop-into").forEach((n) => n.classList.remove("drop-above", "drop-below", "drop-into")); });
    return node;
  }

  function zoneOf(node: HTMLElement, e: DragEvent, entry: Entry, item: Item | null): Zone {
    const box = node.getBoundingClientRect(), at = (e.clientY - box.top) / Math.max(1, box.height);
    if (!item && entry.group) return at < 0.25 ? "above" : at > 0.75 ? "below" : "into";
    return at < 0.5 ? "above" : "below";
  }
  function mark(node: HTMLElement, zone: Zone | null): void {
    node.classList.toggle("drop-above", zone === "above"); node.classList.toggle("drop-below", zone === "below"); node.classList.toggle("drop-into", zone === "into");
  }

  async function drop(entry: Entry, item: Item | null, zone: Zone): Promise<void> {
    const moving = dragging, whole = draggingGroup; dragging = []; draggingGroup = null;
    if (!moving.length) return;
    const targetId = item ? item.id : entry.group ? entry.id : entry.items[0]!.id;
    if (moving.includes(targetId) || whole === targetId) return;
    const ops: Op[] = [];
    if (whole) {      // a group moves as one thing, and never into another group
      if (zone === "into" || item?.group) return editor.message("A group cannot go inside another group. Move its objects instead.", true);
      ops.push({ op: "place_elements", slide_id: slide().id, element_ids: [whole], target_id: targetId, position: zone });
    } else {
      const parent = zone === "into" ? entry.id : item?.group ?? null;
      if ((moving.map(byId).filter(Boolean) as Item[]).some((o) => (o.group ?? null) !== parent)) ops.push({ op: "set_parent", slide_id: slide().id, element_ids: moving, parent_id: parent });
      if (zone !== "into") ops.push({ op: "place_elements", slide_id: slide().id, element_ids: moving, target_id: targetId, position: zone });
    }
    if (ops.length) await editor.edit(ops);
  }

  function setIsolating(on: boolean): void {
    isolating = on;
    controls.isolate.setAttribute("aria-pressed", String(on));
    controls.isolate.textContent = on ? "Show all" : "Isolate";
    applyIsolation();
  }
  function applyIsolation(): void {
    const keep = editor.selection;
    editor.surface.querySelectorAll<SVGElement>("[data-object]").forEach((n) => {
      const dim = isolating && keep.size > 0 && !keep.has(n.getAttribute("data-object")!);
      n.style.opacity = dim ? "0.12" : "";
      n.style.pointerEvents = dim ? "none" : "";
    });
  }

  function matches(o: Item, q: string): boolean {
    return [label(o), o.kind, textOf(o), o.accessibility?.alt_text ?? "", o.group ? (o.groupName ?? "") : ""].some((s) => s.toLowerCase().includes(q));
  }

  function render(): void {
    const q = controls.search.value.trim().toLowerCase();
    const rows: HTMLElement[] = [];
    const all = entries();
    if (q) {
      for (const e of all) for (const o of e.items) if (matches(o, q)) rows.push(row({ id: o.id, group: false, name: label(o), items: [o], z: z(o), order: 0 }, o, 0));
      controls.note.textContent = rows.length ? `${rows.length} found` : "Nothing matches.";
    } else {
      for (const e of all) {
        if (!e.group) { rows.push(row(e, e.items[0]!, 0)); continue; }
        rows.push(row(e, null, 0));
        if (!collapsed.has(e.id)) e.items.forEach((o) => rows.push(row(e, o, 1)));
      }
      controls.note.textContent = "";
    }
    const art = editor.model.scene.commands.filter((c) => c.master);
    if (art.length && !q) {
      rows.push(h("div", { class: "layer-heading", text: "From the template (change it in Templates)", role: "presentation" }),
        ...art.map((c) => h("div", { class: "layer-row template", role: "treeitem", attrs: { "aria-level": 1, "aria-disabled": "true", "aria-selected": "false", "aria-label": `${c.name || c.kind}, from the template` } },
          h("span", { class: "layer-gap" }), h("span", { class: "layer-kind", text: KIND[c.kind] ?? "·", attrs: { "aria-hidden": "true" } }), h("span", { class: "layer-name", text: c.name || c.kind }),
          h("span", { class: "layer-tag", text: "template" }))));
    }
    tree.replaceChildren(...rows);
    sync();
    if (focused) tree.querySelector<HTMLElement>(`[data-row="${CSS.escape(focused)}"]`)?.setAttribute("tabindex", "0");
  }

  /** The selection changed: mark the rows without rebuilding them. */
  function sync(): void {
    for (const r of tree.querySelectorAll<HTMLElement>("[data-row]")) {
      const on = clickIds(r.dataset["row"]!).every((i) => editor.selection.has(i));
      r.classList.toggle("selected", on); r.setAttribute("aria-selected", String(on));
    }
    applyIsolation();
  }

  tree.addEventListener("keydown", (e) => {
    const target = (e.target as HTMLElement).closest<HTMLElement>("[data-row]");
    if (!target || (e.target as HTMLElement).closest("button") && e.key !== "ArrowUp" && e.key !== "ArrowDown") return;
    const rows = rowIds(), at = rows.indexOf(target.dataset["row"]!);
    const id = rows[at]!;
    if ((e.key === "ArrowUp" || e.key === "ArrowDown") && e.altKey) {
      e.preventDefault();
      const neighbour = rows[at + (e.key === "ArrowUp" ? -1 : 1)];
      if (neighbour) { draggingGroup = entries().some((x) => x.group && x.id === id) ? id : null; dragging = clickIds(id); void drop(entries().find((x) => x.id === neighbour || x.items.some((o) => o.id === neighbour)) ?? entries()[0]!, byId(neighbour) ?? null, e.key === "ArrowUp" ? "above" : "below"); }
    } else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
      e.preventDefault();
      const next = rows[at + (e.key === "ArrowUp" ? -1 : 1)];
      if (next) { focused = next; const n = tree.querySelector<HTMLElement>(`[data-row="${CSS.escape(next)}"]`)!; tree.querySelectorAll("[data-row]").forEach((r) => r.setAttribute("tabindex", "-1")); n.setAttribute("tabindex", "0"); n.focus(); if (e.shiftKey) { onSelect([...new Set([...editor.selection, ...clickIds(next)])]); } }
    } else if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      const g = entries().find((x) => x.group && x.id === id);
      if (g) { if (e.key === "ArrowRight") collapsed.delete(id); else collapsed.add(id); render(); tree.querySelector<HTMLElement>(`[data-row="${CSS.escape(id)}"]`)?.focus(); }
    } else if (e.key === "Enter" || e.key === " ") { e.preventDefault(); target.click(); }
    else if (e.key === "F2") { const o = byId(id); const g = entries().find((x) => x.group && x.id === id); void rename(id, o ? label(o) : g?.name ?? "", o ? [o] : g?.items ?? [], !o); }
  });
  controls.search.addEventListener("input", render);
  controls.isolate.addEventListener("click", () => setIsolating(!isolating));
  return { render, sync };
}
