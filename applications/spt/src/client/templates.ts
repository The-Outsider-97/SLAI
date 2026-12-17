/** The Templates tab of the left panel, the Layout menu, and the bar shown while a template itself is being edited.
 *  The server owns the templates (built-in designs, My Templates, applying them); this file only shows and asks. */
import { ApiError, confirmDialog, glyph, h, openDialog, openMenu, promptDialog, saveBlob, toast } from "./kit.js";
import { display, type Scene } from "./scene.js";
import type { Editor, LayoutRef, Op, State } from "./types.js";

interface Card {
  id: string; name: string; description: string; category: string; version: number; builtin: boolean;
  colors: string[]; layouts: { key: string; role: string; name: string }[];
}
interface Preview { template: { id: string; version: number; digest: string }; revision: number; warnings: string[]; slides: number; scenes: { id: string; scene: Scene }[]; kept: number }

const ROLES: Record<string, string> = {
  title: "Title slide", section: "Section divider", content: "Title and content", "two-column": "Two columns", "text-image": "Text and picture",
  "full-image": "Full picture", data: "Data or diagram", summary: "Summary", closing: "Closing", blank: "Blank",
};
const PLACEHOLDERS: [string, string][] = [["title", "Title"], ["subtitle", "Subtitle"], ["body", "Body text"], ["body2", "Second column"], ["image", "Picture"], ["author", "Author"], ["date", "Date"]];
const CATEGORIES = ["Business", "Creative", "Lifestyle", "Technical", "Basic", "Custom"];
export const roleName = (role?: string | null): string => (role && ROLES[role]) || "";

export function templates(editor: Editor, deps: { adopt(state: State, note: string): Promise<void> }) {
  const $ = <T extends HTMLElement>(id: string): T => document.getElementById(id) as T;
  const panel = $("slidesPanel"), full = panel.querySelector<HTMLElement>(".full")!;
  const tabs = { slides: $("paneSlides"), templates: $("paneTemplates") };
  const panes = { slides: $("slidesPane"), templates: $("templatesPane") };
  const scroll = { slides: 0, templates: 0 };
  let view: "slides" | "templates" = "slides";
  let cards: Card[] = [];
  let selected = "";
  let layoutKey = "";
  let loaded = false;
  const thumbs = new Map<string, Scene>();
  let queue: { node: SVGSVGElement; id: string; key: string; version: number }[] = [];
  let busy = 0;

  /* ------------------------------------------------------------ tabs */
  function show(next: "slides" | "templates"): void {
    if (next === view) return;
    scroll[view] = full.scrollTop;
    view = next;
    for (const name of ["slides", "templates"] as const) {
      const on = name === view;
      panes[name].hidden = !on;
      tabs[name].setAttribute("aria-selected", String(on));
      tabs[name].tabIndex = on ? 0 : -1;
    }
    panel.dataset["view"] = view;
    full.scrollTop = scroll[view];     // each tab comes back as it was left
    if (view === "templates" && !loaded) void refresh();
  }
  tabs.slides.onclick = () => show("slides");
  tabs.templates.onclick = () => show("templates");
  for (const tab of Object.values(tabs)) {
    tab.onkeydown = (event) => {
      if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
      event.preventDefault();
      const next = tab === tabs.slides ? "templates" : "slides";
      show(next);
      tabs[next].focus();
    };
  }
  $("templatesOpen").onclick = () => { show("templates"); tabs.templates.focus(); };

  /* ------------------------------------------------------------ pictures of layouts */
  async function pump(): Promise<void> {
    while (busy < 3 && queue.length) {
      const job = queue.shift()!;
      if (!job.node.isConnected) continue;
      const name = `${job.id}@${job.version}/${job.key}`;
      const known = thumbs.get(name);
      if (known) { display(job.node, known); continue; }
      busy++;
      editor.api.get<Scene>(`/templates/${encodeURIComponent(job.id)}/layouts/${encodeURIComponent(job.key)}`)
        .then((scene) => {
          if (thumbs.size >= 160) thumbs.delete(thumbs.keys().next().value!);
          thumbs.set(name, scene);
          if (job.node.isConnected) display(job.node, scene);
        })
        .catch(() => { /* the name under the picture is enough */ })
        .finally(() => { busy--; void pump(); });
    }
  }
  const observer = new IntersectionObserver((entries) => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      observer.unobserve(entry.target);
      const node = entry.target as SVGSVGElement;
      queue.push({ node, id: node.dataset["template"]!, key: node.dataset["layout"]!, version: Number(node.dataset["version"]) });
    }
    void pump();
  }, { root: null, rootMargin: "120px" });
  function thumb(card: Card, key: string): SVGSVGElement {
    const node = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    node.setAttribute("class", "tpl-thumb");
    node.setAttribute("aria-hidden", "true");
    node.setAttribute("viewBox", "0 0 16 9");
    node.dataset["template"] = card.id;
    node.dataset["layout"] = key;
    node.dataset["version"] = String(card.version);
    node.style.background = card.colors[0] ?? "#fff";
    observer.observe(node);
    return node;
  }

  /* ------------------------------------------------------------ the list */
  let listing = 0;     // numbers the list requests: an answer to an older one never replaces a newer one
  async function refresh(): Promise<void> {
    const q = ($<HTMLInputElement>("tplSearch").value || "").trim();
    const category = $<HTMLSelectElement>("tplCategory").value;
    const mine = ++listing;
    try {
      const data = await editor.api.get<{ templates: Card[]; categories: string[] }>("/templates", { q, category });
      if (mine !== listing) return;
      cards = data.templates;
      loaded = true;
      const pick = $<HTMLSelectElement>("tplCategory");
      if (pick.options.length <= 1) for (const name of CATEGORIES) pick.append(new Option(name, name));
      if (!cards.some((c) => c.id === selected)) { selected = ""; layoutKey = ""; }
      paint();
    } catch (e) {
      if (mine === listing) editor.message(e instanceof Error ? e.message : String(e), true);
    }
  }
  function paint(): void {
    usedSignature = JSON.stringify(editor.model?.templates ?? []);
    const list = $("tplList");
    observer.disconnect();
    const group = (title: string, items: Card[], empty = ""): HTMLElement | null => {
      if (!items.length && !empty) return null;
      return h("section", { class: "tpl-group", attrs: { "aria-label": title } },
        h("h3", { text: title }),
        items.length ? h("div", { class: "tpl-grid" }, ...items.map(cardButton)) : h("p", { class: "muted", text: empty }));
    };
    const blank = cards.filter((c) => c.id === "blank");
    const built = cards.filter((c) => c.builtin && c.id !== "blank");
    const mine = cards.filter((c) => !c.builtin);
    const filtering = Boolean($<HTMLInputElement>("tplSearch").value.trim() || $<HTMLSelectElement>("tplCategory").value);
    list.replaceChildren(...[
      group("Blank", blank), group("Built-in", built),
      group("My templates", mine, filtering ? "" : "Templates you save appear here."),
    ].filter((n): n is HTMLElement => Boolean(n)));
    if (!cards.length) list.replaceChildren(h("p", { class: "muted", text: "No templates match." }));
    detail();
  }
  function cardButton(card: Card): HTMLElement {
    const used = editor.model?.templates.find((t) => t.id === card.id);
    return h("button", {
      class: "tpl-card" + (card.id === selected ? " selected" : ""), type: "button", title: card.description,
      attrs: { "aria-pressed": String(card.id === selected), "data-template": card.id },
      on: { click: () => choose(card.id) },
    }, thumb(card, (card.layouts.find((l) => l.role === (card.id === "blank" ? "blank" : "title")) ?? card.layouts[0]!).key),
    h("span", { class: "tpl-name", text: card.name }),
    used ? h("span", { class: "tpl-used", text: "In this deck" }) : null);
  }
  function choose(id: string): void {
    selected = id === selected ? "" : id;
    layoutKey = "";
    paint();
    if (selected) $("tplDetail").scrollIntoView({ block: "nearest" });
  }

  /* ------------------------------------------------------------ the chosen template */
  const current = (): Card | undefined => cards.find((c) => c.id === selected);
  function detail(): void {
    const box = $("tplDetail"), card = current();
    box.hidden = !card;
    if (!card) return box.replaceChildren();
    const inDeck = editor.model?.templates.find((t) => t.id === card.id);
    const newer = inDeck && inDeck.version < card.version;
    const picks = editor.slidePicks();
    const layout = card.layouts.find((l) => l.key === layoutKey);
    const more = h("button", { class: "btn small ghost", type: "button", title: "More", attrs: { "aria-haspopup": "menu", "aria-label": "More actions for " + card.name }, text: "⋯" });
    more.onclick = () => manage(card, more);
    box.replaceChildren(
      h("h3", { text: card.name }),
      h("p", { class: "muted", text: card.description }),
      h("p", { class: "tpl-meta", text: `${card.builtin ? "Built-in" : "Mine"} · ${card.category} · ${card.layouts.length} layouts` + (inDeck ? ` · used on ${inDeck.slides} slide${inDeck.slides === 1 ? "" : "s"}` : "") }),
      h("div", { class: "row tpl-actions" },
        h("button", { class: "btn small primary", type: "button", text: "New presentation", title: "Start a new presentation in this template (opens in a new tab)", on: { click: () => void create(card) } }),
        h("button", { class: "btn small", type: "button", text: newer ? "Update this deck…" : inDeck ? "Re-apply…" : "Apply to deck…", title: "Put this template into the presentation you are editing", on: { click: () => void applyDialog(card) } }),
        more),
      h("h4", { text: "Layouts" }),
      h("div", { class: "tpl-grid layouts", attrs: { role: "group", "aria-label": card.name + " layouts" } }, ...card.layouts.map((l) =>
        h("button", {
          class: "tpl-layout" + (l.key === layoutKey ? " selected" : ""), type: "button", title: l.name,
          attrs: { "aria-pressed": String(l.key === layoutKey) }, on: { click: () => { layoutKey = l.key === layoutKey ? "" : l.key; detail(); } },
        }, thumb(card, l.key), h("span", { class: "tpl-name", text: l.name })))),
      h("div", { class: "row tpl-actions" },
        h("button", { class: "btn small", type: "button", text: "Apply to this slide", disabled: !layout, on: { click: () => void layoutTo(card, layoutKey, [editor.model.slide.id]) } }),
        h("button", { class: "btn small", type: "button", text: "Add new slide", disabled: !layout, on: { click: () => void addWith(card, layoutKey) } }),
        ...(picks.length > 1 ? [h("button", { class: "btn small", type: "button", text: `Apply to ${picks.length} selected slides`, disabled: !layout, on: { click: () => void layoutTo(card, layoutKey, picks) } })] : [])),
      ...(!layout ? [h("small", { class: "muted", text: "Choose a layout to use it on a slide." })] : []),
    );
  }
  function manage(card: Card, anchor: HTMLElement): void {
    openMenu(anchor, [
      { label: "Edit template", icon: "edit", title: card.builtin ? "Opens a copy: built-in templates are protected" : "Edit this template", run: () => void edit(card) },
      { label: "Duplicate", icon: "duplicate", run: () => void change({ action: "duplicate", id: card.id }, "Duplicated " + card.name) },
      { label: "Rename…", icon: "edit", disabled: card.builtin, run: () => void rename(card) },
      { label: "Export…", icon: "save", run: () => void exportTemplate(card) },
      "separator",
      { label: "Delete", icon: "trash", danger: true, disabled: card.builtin, run: () => void remove(card) },
    ], { label: card.name + " actions" });
  }
  async function change(body: Record<string, unknown>, note: string): Promise<void> {
    try {
      await editor.api.post("/templates/manage", body);
      toast(note);
      await refresh();
    } catch (e) { toast(e instanceof Error ? e.message : String(e), { kind: "error" }); }
  }
  async function rename(card: Card): Promise<void> {
    const name = await promptDialog({ title: "Rename template", label: "Name", value: card.name, maxLength: 120, confirmLabel: "Rename" });
    if (name?.trim()) await change({ action: "rename", id: card.id, name: name.trim() }, "Renamed");
  }
  async function remove(card: Card): Promise<void> {
    if (await confirmDialog({ title: "Delete template", message: `Delete “${card.name}”?`, detail: "Presentations already made from it keep their design.", confirmLabel: "Delete", danger: true }))
      await change({ action: "delete", id: card.id }, "Deleted " + card.name);
  }
  async function exportTemplate(card: Card): Promise<void> {
    try {
      const file = await editor.api.download(`/templates/${encodeURIComponent(card.id)}/export`);
      saveBlob(file.blob, file.filename);
    } catch (e) { toast(e instanceof Error ? e.message : String(e), { kind: "error" }); }
  }

  /* ------------------------------------------------------------ using a template */
  const body = (extra: Record<string, unknown>) => ({ ...editor.version(), slide: editor.model.slide.id, ...extra });
  async function create(card: Card): Promise<void> {
    await editor.edit();
    await editor.enqueue(async () => {
      const next = await editor.api.post<State>("/templates/new", { ...editor.version(), template: card.id, title: "Untitled" });
      await deps.adopt(next, `New presentation from ${card.name}`);
    });
  }
  async function edit(card: Card): Promise<void> {
    await editor.edit();
    await editor.enqueue(async () => {
      const next = await editor.api.post<State>("/templates/edit", { ...editor.version(), template: card.id });
      await deps.adopt(next, card.builtin ? `Editing a copy of ${card.name}` : `Editing ${card.name}`);
    });
  }
  /** One layout on the chosen slides: applied at once (Undo puts the slides back). */
  async function layoutTo(card: Card, key: string, ids: string[]): Promise<void> {
    await editor.edit();
    await editor.enqueue(async () => {
      const next = await editor.api.post<State>("/templates/apply", body({ template: card.id, scope: "layout", slide_ids: ids, layout: key }));
      editor.render(next);
      editor.message(next.warnings?.length ? next.warnings.join(" ") : `${ids.length === 1 ? "Slide" : ids.length + " slides"} now use ${card.layouts.find((l) => l.key === key)?.name}`);
    });
  }
  async function addWith(card: Card, key: string): Promise<void> {
    await editor.edit();
    const before = new Set(editor.model.slides.map((s) => s.id));
    await editor.enqueue(async () => {
      const next = await editor.api.post<State>("/templates/apply", body({ template: card.id, scope: "insert", slide_ids: [editor.model.slide.id], layout: key }));
      const added = next.slides.find((s) => !before.has(s.id));
      editor.render(added ? await editor.api.get<State>("/document", { slide: added.id }) : next);
      editor.message("Added a slide");
    });
  }
  async function applyDialog(card: Card): Promise<void> {
    await editor.edit();
    const inDeck = editor.model.templates.find((t) => t.id === card.id);
    let scope: "all" | "theme" = "all";
    const preview = h("div", { class: "tpl-preview", attrs: { "aria-live": "polite" } });
    const notes = h("ul", { class: "tpl-notes" });
    const summary = h("p", { class: "muted" });
    let ticket = 0;
    let shown = "";      // the template version the preview on screen was made from; Apply sends it, so a changed template is refused
    async function look(): Promise<void> {
      const mine = ++ticket;
      shown = "";
      summary.textContent = "Checking…";
      try {
        const result = await editor.api.post<Preview>("/templates/apply", body({ template: card.id, scope, preview: true }));
        if (mine !== ticket) return;
        shown = result.template.digest;
        summary.textContent = scope === "theme" ? "Only the colours and fonts change." : `${result.slides} slide${result.slides === 1 ? "" : "s"} will change layout. Words, pictures, notes and animations stay.` + (result.scenes.length < result.slides ? ` Previewing the first ${result.scenes.length}.` : "");
        preview.replaceChildren(...result.scenes.map((row) => {
          const node = document.createElementNS("http://www.w3.org/2000/svg", "svg");
          node.setAttribute("class", "tpl-thumb");
          node.setAttribute("aria-hidden", "true");
          display(node, row.scene);
          return node;
        }));
        notes.replaceChildren(...result.warnings.map((w) => h("li", { text: w })));
      } catch (e) {
        if (mine === ticket) summary.textContent = e instanceof Error ? e.message : String(e);
      }
    }
    const option = (value: "all" | "theme", title: string, note: string): HTMLElement => {
      const radio = h("input", { type: "radio", attrs: { name: "tpl-scope", value } });
      radio.checked = value === scope;
      radio.onchange = () => { scope = value; void look(); };
      return h("label", { class: "tpl-option" }, radio, h("span", {}, h("strong", { text: title }), h("small", { text: note })));
    };
    const dialog = openDialog<true>({
      title: inDeck && inDeck.version < card.version ? `Update to ${card.name} (newer version)` : `Apply ${card.name}`,
      size: "wide",
      body: h("div", { class: "tpl-dialog" },
        option("all", "Whole deck", "Every slide takes the layout that matches its role. A slide’s own moves and edits are kept."),
        option("theme", "Colours and fonts only", "The look changes; every slide keeps its layout."),
        summary, preview, notes,
        h("small", { class: "muted", text: "You can undo this with one Undo." })),
      actions: [{
        label: "Apply", kind: "primary", run: async (): Promise<true | undefined> => {
          if (!shown) { editor.message("Wait for the preview to finish, then apply.", true); return undefined; }
          let applied = false;
          await editor.enqueue(async () => {
            try {
              const next = await editor.api.post<State>("/templates/apply", body({ template: card.id, scope, template_digest: shown }));
              editor.render(next);
              editor.message(next.warnings?.length ? next.warnings.join(" ") : `Applied ${card.name}`);
              applied = true;
            } catch (e) {
              if (e instanceof ApiError && e.code === "conflict") void look();    // the template moved on: show the new preview, apply nothing
              throw e;
            }
          });
          if (!applied) return undefined;      // the dialog stays open on whatever went wrong
          return true;
        },
      }],
    });
    void look();
    await dialog.result;
  }

  /* ------------------------------------------------------------ my templates */
  async function saveDialog(): Promise<void> {
    await editor.edit();
    const editing = editor.model.templateEdit;
    const name = h("input", { type: "text", value: editing?.name ?? (editor.model.title === "Untitled" ? "" : editor.model.title), attrs: { maxlength: "120", required: "", "aria-label": "Template name" } });
    const note = h("textarea", { rows: 3, attrs: { maxlength: "600", "aria-label": "Description" } });
    note.value = editing?.description ?? "";
    const category = h("select", { attrs: { "aria-label": "Category" } }, ...CATEGORIES.map((c) => new Option(c, c)));
    category.value = editing?.category && CATEGORIES.includes(editing.category) ? editing.category : "Custom";
    const picks = editor.slidePicks();
    const copy = h("input", { type: "checkbox" });
    const only = h("input", { type: "checkbox" });
    only.checked = picks.length > 1;
    const dialog = openDialog<true>({
      title: editing ? "Save template" : "Save as template",
      body: h("div", { class: "tpl-dialog" },
        h("label", { class: "field" }, "Name", name),
        h("label", { class: "field" }, "Description", note),
        h("label", { class: "field" }, "Category", category),
        editing ? null : h("p", { class: "muted", text: "Keeps the master design and one layout for each slide. Words, notes, animations and agent history stay behind." }),
        editing && !editing.builtin ? h("label", { class: "switch" }, copy, h("span", { text: "Save as a new template instead of updating this one" })) : null,
        editing || picks.length < 2 ? null : h("label", { class: "switch" }, only, h("span", { text: `Only the ${picks.length} selected slides` }))),
      actions: [{
        label: "Save", kind: "primary", run: async () => {
          if (!name.value.trim()) { name.focus(); return undefined; }
          let result: { template: Card; warnings: string[] };
          try {
            result = await editor.api.post<{ template: Card; warnings: string[] }>("/templates/save", {
              ...editor.version(), name: name.value.trim(), description: note.value, category: category.value,
              ...(editing && copy.checked ? { as_new: true } : {}),
              ...(!editing && only.checked ? { slide_ids: picks } : {}),
            });
          } catch (e) {
            if (e instanceof ApiError && e.code === "conflict" && editing && !editing.builtin) {
              copy.checked = true;      // another window changed or removed it: keep this one as a copy, or close and reopen it
              copy.focus();
              throw new Error(`${e.message} “Save as a new template” is now ticked so your work is kept as a copy; close this and reopen the template to take the other change instead.`);
            }
            throw e;
          }
          toast(`Saved ${result.template.name}` + (result.warnings.length ? ". " + result.warnings.join(" ") : ""));
          selected = result.template.id;
          await refresh();
          show("templates");
          return true;
        },
      }],
    });
    await dialog.result;
  }
  $("tplSave").onclick = () => void saveDialog();
  $("tplImport").onclick = () => $<HTMLInputElement>("tplFile").click();
  $<HTMLInputElement>("tplFile").onchange = async (event) => {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0];
    input.value = "";
    if (!file) return;
    try {
      const card = await editor.api.upload<Card>("/templates/import", file);
      toast(`Imported ${card.name}`);
      selected = card.id;
      await refresh();
    } catch (e) { toast(e instanceof Error ? e.message : String(e), { kind: "error" }); }
  };
  let typing = 0;
  $("tplSearch").oninput = () => { clearTimeout(typing); typing = window.setTimeout(() => void refresh(), 180); };
  $("tplCategory").onchange = () => void refresh();

  /* ------------------------------------------------------------ the Layout menu and template editing */
  const layoutsOf = (): { name: string; items: LayoutRef[] }[] => {
    const groups = new Map<string, { name: string; items: LayoutRef[] }>();
    for (const l of editor.model.layouts) {
      if (!l.template) continue;
      groups.set(l.template, groups.get(l.template) ?? { name: l.template_name ?? l.template, items: [] });
      groups.get(l.template)!.items.push(l);
    }
    return [...groups.values()];
  };
  function layoutMenu(anchor: HTMLElement): void {
    const slide = editor.model.slide, groups = layoutsOf();
    if (!groups.length) {
      openMenu(anchor, [{ label: "Choose a template…", icon: "layout", run: () => { show("templates"); tabs.templates.focus(); } }], { label: "Layout" });
      return;
    }
    const entries: Parameters<typeof openMenu>[1] = [];
    for (const group of groups) {
      entries.push({ label: group.name, disabled: true, run: () => undefined });
      for (const l of group.items)
        entries.push({
          label: (l.id === slide.layout_id ? "✓ " : "   ") + l.name, title: roleName(l.role),
          run: () => void editor.edit([{ op: "set_layout", slide_id: slide.id, layout_id: l.id }]),
        });
      entries.push("separator");
    }
    entries.push({ label: "More templates…", icon: "layout", run: () => { show("templates"); tabs.templates.focus(); } });
    openMenu(anchor, entries, { label: "Layout" });
  }
  $("layoutMenu").onclick = () => layoutMenu($("layoutMenu"));
  $("resetSlide").onclick = () => {
    const ids = editor.model.slide.elements.filter((o) => o.placeholder).map((o) => o.id);
    if (!ids.length) return editor.message("This slide has no placeholders to reset.");
    void editor.edit(ids.map((id): Op => ({ op: "restore_placeholder", element_id: id })));
  };

  const bar = $("templateBar");
  function roleMenu(anchor: HTMLElement): void {
    const slide = editor.model.slide;
    openMenu(anchor, Object.entries(ROLES).map(([role, name]) => ({
      label: name, run: () => void editor.edit([{ op: "update_slide", slide_id: slide.id, updates: { source_refs: [{ template_layout: { key: role, role } }], title: name } }]),
    })), { label: "Layout role" });
  }
  function barButton(text: string, run: (anchor: HTMLButtonElement) => void, primary = false): HTMLButtonElement {
    const b = h("button", { class: primary ? "btn small primary" : "btn small", type: "button", text });
    b.onclick = () => run(b);
    return b;
  }
  /** Shown while the open presentation is a template being edited. */
  function changed(): void {
    const editing = editor.model.templateEdit;
    bar.hidden = !editing;
    if (!editing) bar.replaceChildren();
    else fillBar(editing);
    // "In this deck" tags and the Apply button follow the deck that is now open
    const used = JSON.stringify(editor.model.templates ?? []);
    if (used !== usedSignature) {
      usedSignature = used;
      if (loaded) paint();
    }
  }
  let usedSignature = "";
  function fillBar(editing: NonNullable<typeof editor.model.templateEdit>): void {
    const master = editor.model.slide.title === "Master" && editor.model.slides[0]?.id === editor.model.slide.id;
    bar.replaceChildren(
      h("span", { class: "grow", text: `Editing template “${editing.name}”` + (editing.builtin ? " (a copy: saving makes your own template)" : "") + (master ? " · Master: shared by every layout" : "") }),
      ...(master ? [] : [barButton("Role ▾", roleMenu)]),
      barButton("Add placeholder ▾", (anchor) => openMenu(anchor, PLACEHOLDERS.map(([role, name]) => ({
        label: name, run: () => void editor.edit([{ op: "add_placeholder", slide_id: editor.model.slide.id, role }]),
      })), { label: "Add placeholder" })),
      barButton("Save template", () => void saveDialog(), true));
  }
  return { show, refresh, changed, picked: () => { if (view === "templates" && selected) detail(); }, view: () => view, glyph };
}
