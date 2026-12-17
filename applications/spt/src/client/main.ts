import { clientFor, documentTabs, type View } from "./tabs.js";
import { setAssetSource } from "./scene.js";
import { timeline } from "./timeline.js";
import { recovery, type SaveState } from "./recovery.js";
import { draftLog } from "./draftlog.js";
import { richText } from "./richtext.js";
import { findReplace } from "./findreplace.js";
import { stylePanel } from "./styling.js";
import { layersPanel } from "./layers.js";
import { shapeTool } from "./shapes.js";
import { dataTool } from "./data.js";
import { home } from "./home.js";
import { uploads, accept } from "./uploads.js";
/** SPT editor. The deck lives in the local Python process; this page shows it and sends edits as native SPT operations.
 *  A change applies as soon as a field is left (as in SLAI Writer's ribbon), and every request runs in order on one queue. */
import {
  ApiError, DEFAULT_APPEARANCE, appearanceControls, applyAppearance, confirmDialog, createClient, h, labelled, mountIcons, normaliseAppearance,
  openDialog, openMenu, queryString, ribbonTabs, saveBlob, sidePanel, themeToggle, type Appearance,
} from "./kit.js";
import { assistant } from "./assistant.js";
import { clipboard } from "./clipboard.js";
import { cropping } from "./crop.js";
import { canGroup, canUngroup, readGroups } from "./groups.js";
import { marginLines } from "./margins.js";
import { motion, type EffectName } from "./motion.js";
import { motionPath } from "./path.js";
import { display, notesOf, textOf, styleText } from "./scene.js";
import { sharing, type ShareFormat } from "./share.js";
import { ribbon } from "./ribbon.js";
import { slideList } from "./slidelist.js";
import { templates } from "./templates.js";
import { snapping } from "./snap.js";
import { sounds, type SoundName } from "./sound.js";
import { stage } from "./stage.js";
import type { Editor, Op, SlideRef, State } from "./types.js";

const $ = <T extends HTMLElement = HTMLInputElement>(id: string): T => document.getElementById(id) as unknown as T;
const input = (id: string): HTMLInputElement => $<HTMLInputElement>(id);
const select = (id: string): HTMLSelectElement => $<HTMLSelectElement>(id);
const button = (id: string): HTMLButtonElement => $<HTMLButtonElement>(id);
let api = createClient({ slug: "spt" });
const surface = document.getElementById("canvas") as unknown as SVGSVGElement;

const selection = new Set<string>();
const drafts = new Set<string>();
let model: State;
let appearance: Appearance = { ...DEFAULT_APPEARANCE };
let pending = 0;
let chain: Promise<void> = Promise.resolve();
let navigating = false;
let editFailure = 0;
const version = () => ({ generation: model.generation, revision: model.revision });
const dirty = () => Boolean(model) && (Boolean(inline) || drafts.size > 0 || pending > 0 || tabs.dirty());
const chosen = () => model.slide.elements.filter((o) => selection.has(o.id));
const numeric = (id: string) => Number(input(id).value);
const coord = (value: number) => Number(value.toFixed(3));
const slideLabel = (s: SlideRef, i: number) => `${i + 1} · ${s.title}${s.hidden ? " (hidden)" : ""}`;

function message(value: string, error = false): void {
  $("status").textContent = value;
  $("status").classList.toggle("error", error);
}
function markDirty(): void {
  journal.paint();
  tabs.typing(Boolean(inline)||drafts.size>0);
  $("dirty").hidden = !(model && (drafts.size > 0 || tabs.active()?.dirty));
}
const friendly = (e: unknown) => (e instanceof ApiError ? e.friendly : e instanceof Error ? e.message : String(e));

/** Requests run one after another, so an edit made while another is travelling is neither lost nor sent with a stale revision. */
function enqueue(task: () => Promise<void>): Promise<void> {
  const origin=model?.generation;
  pending++;
  chain = chain.then(async()=>{
    if(origin!==model?.generation)throw Error("The originating presentation is no longer active.");
    await task();
  }).catch(async (e: unknown) => {
    editFailure++;
    message(friendly(e), true);
    if (e instanceof ApiError && e.status === 409 && model) {
      try {render(await api.get<State>("/document", { slide: model.slide.id }));} catch { /* closed elsewhere */ }
    }
    else if (model) render(model);
  }).finally(() => { pending--; });
  return chain;
}

/* ------------------------------------------------------------------ drawing the editor */
function resetSelection(ids: Iterable<string> = []): void {
  selection.clear();
  for (const id of ids) selection.add(id);
}
/** Show the server's value, unless the person is part-way through changing that field. */
function field(id: string, value: unknown): void {
  if (!drafts.has(id)) input(id).value = String(value);
}
function check(id: string, value: boolean): void {
  if (!drafts.has(id)) input(id).checked = value;
}
const hex = (value: unknown, fallback: string) => (typeof value === "string" && /^#[a-f\d]{6}$/i.test(value) ? value : fallback);
const listLabels = () => model.slides.map((s, i) => new Option(slideLabel(s, i), s.id));

function render(next: State): void {
  effects.stop();
  model = next;
  tabs.record(next);
  agents.changed();
  journal.changed();
  const slide = model.slide;
  readGroups(slide);
  resetSelection([...selection].filter((id) => slide.object_ids.includes(id)));
  field("deckTitle", model.title);
  const position = model.slides.findIndex((s) => s.id === slide.id);
  $("position").textContent = `Slide ${position + 1} of ${model.slides.length}`;
  slides.render(slideLabel);
  audio.render();
  select("slidePick").replaceChildren(...listLabels());
  select("slidePick").value = slide.id;
  button("moveMenu").disabled = model.slides.length < 2;
  button("removeSlide").disabled = model.slides.length <= 1;
  button("undo").disabled = !model.history.undo;
  button("redo").disabled = !model.history.redo;
  field("slideTitle", slide.title);
  check("hiddenSlide", slide.hidden);
  field("transition", slide.transition.kind);
  field("transitionTime", slide.transition.duration);
  field("direction", slide.transition.direction || "left");
  field("background", hex(model.scene.background.fill, "#ffffff"));
  field("notes", notesOf(slide.notes));
  const canvas = model.scene.canvas;
  field("canvasW", canvas.width);
  field("canvasH", canvas.height);
  $("sizeLabel").textContent = `${canvas.width} × ${canvas.height} pt`;
  surface.style.setProperty("--ratio", String(canvas.width / canvas.height));
  const link = select("linkTarget").value;
  select("linkTarget").replaceChildren(new Option("No link", ""), ...listLabels());
  if (drafts.has("linkTarget")) select("linkTarget").value = link;
  paintSelection();
  layers.render();
  guides.render();
  effects.render();
  effects.offerDirection();
  button("paste").disabled = !model.clipboard;
  button("paste").title = model.clipboard ? `Paste ${model.clipboard.label} (Ctrl+V)` : "Copy something first";
  tpl.changed();
  markDirty();
}
const gridStep = () => Math.min(360, Math.max(1, Math.round(numeric("gridStep") || 8)));
function redraw(): void {
  display(surface, keys.open() ? keys.scene() : model.scene, { selection, gridStep: input("showGrid").checked ? gridStep() : 0 });
  guides.paint();
  canvas.handles();
  shapesTool.handles();
}
function paintSelection(): void {
  redraw();
  layers.sync();
  const objects = chosen();
  const o = objects.length === 1 ? objects[0]! : null;
  $("count").textContent = selection.size ? `${selection.size} selected` : String(model.slide.elements.length);
  $("objectForm").hidden = !o;
  for (const id of ["arrange", "arrangeMenu"]) button(id).disabled = !selection.size;
  button("deleteObject").disabled = !selection.size || objects.some((i) => i.locked);
  button("copyObjects").disabled = !selection.size;
  button("groupMenu").disabled = !canGroup(objects) && !canUngroup(objects);
  effects.offer();
  keys.changed();
  button("cropImage").disabled = !crop.target();
  button("motionPath").disabled = !paths.target();
  if (!o) { void dataTools.panel(); return; }
  $("cropRow").hidden = o.kind !== "image";
  field("objectName", o.name);
  check("objectLock", o.locked);
  for (const el of $("objectForm").querySelectorAll<HTMLInputElement>("input, select, textarea")) el.disabled = o.locked && el.id !== "objectLock";
  for (const [id, key] of [["x", "x"], ["y", "y"], ["w", "width"], ["h", "height"]] as const) field(id, coord(o.bounds[key]));
  field("rot", coord(((model.scene.commands.find((c) => c.id === o.id)?.transform.rotation ?? 0) % 360 + 360) % 360));
  $("textRow").hidden = $("fontRow").hidden = $("textOptions").hidden = !["shape","text"].includes(o.kind);
  $("paintRow").hidden = o.kind !== "shape";
  $("shapeRow").hidden = o.kind !== "shape";
  $("colorRow").hidden = !["text", "shape"].includes(o.kind);
  field("objectText", o.payload.paragraphs ? textOf(o.payload) : "");
  void shapesTool.panel();
  void dataTools.panel();
  styleTool.panel();
  const style = (model.scene.commands.find((c) => c.id === o.id)?.style || o.style) as any;
  field("color", hex(o.kind === "text" ? style.color : style.fill, o.kind === "text" ? "#172c25" : "#427865"));
  field("fontSize", style.font_size || 24);
  field("textColor", hex(style.color, "#172c25"));
  field("stroke", hex(style.stroke, "#26394a"));
  for (const [k,v] of Object.entries({font_family:"Arial",font_weight:style.bold?700:400,line_spacing:1.15,
      paragraph_spacing:0,letter_spacing:0,padding:o.kind==="shape"?6:0,align:o.kind==="shape"?"center":"left",
      vertical_align:o.kind==="shape"?"middle":"top",text_fit:"fixed",overflow_mode:"clip",stroke_width:1,opacity:1}))
    field(k,style[k]??v);
  for (const k of ["italic","underline","strike","wrap"]) check(k,style[k]??(k==="wrap"));
  // Growing is for a text box; a shape keeps its own shape.
  for (const option of select("text_fit").querySelectorAll<HTMLOptionElement>('option[value="grow"]')) option.hidden = option.disabled = o.kind !== "text";
  field("linkTarget", o.action?.slide_id || "");
  field("altText", o.accessibility.alt_text || "");
}
/* ------------------------------------------------------------------ edits */
/** Native operations for the fields the person has changed. Read straight away, while the selection they belong to is current. */
function draftOperations(): Op[] {
  const ops: Op[] = [], s = model.slide, o = chosen()[0];
  for (const id of drafts) {
    const el = input(id);
    if (!el.checkValidity()) {
      el.reportValidity();
      throw Error("Check the highlighted field.");
    }
  }
  if (drafts.has("deckTitle")) ops.push({ op: "rename_presentation", title: input("deckTitle").value });
  if (drafts.has("canvasW") || drafts.has("canvasH")) ops.push({ op: "resize_canvas", width: numeric("canvasW"), height: numeric("canvasH") });
  const props: Op = {};
  if (drafts.has("slideTitle")) props["title"] = input("slideTitle").value;
  if (drafts.has("hiddenSlide")) props["hidden"] = input("hiddenSlide").checked;
  if (drafts.has("background")) props["background"] = { ...s.background, fill: input("background").value };
  if (drafts.has("notes")) props["notes"] = input("notes").value ? input("notes").value.split("\n") : [];
  if (Object.keys(props).length) ops.push({ op: "update_slide", slide_id: s.id, updates: props });
  if (["transition", "transitionTime", "direction"].some((key) => drafts.has(key))) {
    const kind = select("transition").value;
    if (kind !== "cut" && !numeric("transitionTime")) input("transitionTime").value = "0.4";
    const sound = s.transition.sound;
    ops.push({ op: "set_transition", slide_id: s.id, transition: { kind, duration: kind === "cut" ? 0 : numeric("transitionTime"), direction: select("direction").value, ...(kind==="morph" ? {morph:s.transition.morph || {}} : {}), ...(sound ? { sound } : {}) } });
  }
  if (o && selection.size === 1) {
    const updates: Op = {};
    if (drafts.has("objectName")) updates["name"] = input("objectName").value;
    if (["x", "y", "w", "h"].some((key) => drafts.has(key))) updates["bounds"] = { x: numeric("x"), y: numeric("y"), width: numeric("w"), height: numeric("h") };
    if (drafts.has("rot")) {
      const was = model.scene.commands.find((c) => c.id === o.id)?.transform.rotation ?? 0, wanted = numeric("rot");
      if (Math.abs(wanted - was) > 1e-6) ops.push({ op: "rotate_elements", slide_id: s.id, element_ids: [o.id], delta: wanted - was });
    }
    if (drafts.has("objectText")) ops.push({ op: "set_text", element_id: o.id, text: input("objectText").value });
    const styling = ["font_family","font_weight","italic","underline","strike","textColor","align","vertical_align","padding",
      "letter_spacing","line_spacing","paragraph_spacing","wrap","text_fit","overflow_mode","stroke","stroke_width","opacity"];
    if (drafts.has("color") || drafts.has("fontSize") || styling.some(k=>drafts.has(k))) {
      const style = { ...o.style };
      if (drafts.has("color")) {
        style[o.kind === "text" ? "color" : "fill"] = input("color").value;
        if (o.kind !== "text") delete style["fill_paint"];       // choosing a plain colour replaces a gradient or pattern
      }
      if (drafts.has("fontSize")) style.font_size = numeric("fontSize");
      for (const k of styling) if (drafts.has(k)) {
        const el=input(k);
        style[k==="textColor"?"color":k] = el.type==="checkbox"?el.checked:el.type==="number"?numeric(k):el.value;
      }
      updates["style"] = style;
    }
    if (drafts.has("altText")) updates["accessibility"] = { ...o.accessibility, alt_text: input("altText").value || null };
    if (drafts.has("objectLock")) updates["locked"] = input("objectLock").checked;
    if (drafts.has("linkTarget")) ops.push({ op: "set_slide_link", element_id: o.id, target_slide_id: select("linkTarget").value || null });
    if (Object.keys(updates).length) ops.push({ op: "update_element", element_id: o.id, updates, unlock: o.locked && updates["locked"] === false });
  }
  return ops;
}
/** Send pending field changes, then `operations`, as one revision. `ids` becomes the selection afterwards. Pass a function for
 *  operations that depend on where things are now: it runs when the request is sent, after the edits queued before it. */
function edit(operations: Op[] | (() => Op[]) = [], options: { action?: "undo" | "redo"; select_added_slide?: boolean } = {}, ids?: string[]): Promise<void> {
  if (!model) return chain;
  let typed: Op[];
  try {
    typed = draftOperations();
  } catch (e) {
    message(friendly(e), true);
    editFailure++;
    return chain;
  }
  drafts.clear();
  if (!typed.length && Array.isArray(operations) && !operations.length && !options.action) return chain;
  const slide = model.slide.id;
  const began = model.revision, typedWork = typed.length > 0;
  const landed = enqueue(async () => {
    const ops = keys.capture([...typed, ...(Array.isArray(operations) ? operations : operations())]);
    if (!ops.length && !options.action) return;
    const next = await api.post<State>("/edit", { ...version(), slide, operations: ops, ...options });
    if (ids) resetSelection(ids);
    render(next);
    if (!options.action) await growTexts();
    message(next.warnings?.length ? next.warnings.join(" ") : "Edited");
  });
  if (typedWork) void log.applied("fields:" + slide, began, landed);     // the typed fields are in the document now
  return landed;
}
/** Give each text box that grows with its words the height its text needs, as part of the edit just made. */
async function growTexts(): Promise<void> {
  const ops: Op[] = [];
  for (const item of model.slide.elements) {
    if (item.kind !== "text" || item.style["text_fit"] !== "grow" || item.locked) continue;
    const block = surface.querySelector<HTMLElement>('[data-object="' + CSS.escape(item.id) + '"] .slide-text')?.firstElementChild as HTMLElement | null;
    const need = block ? coord(block.offsetHeight + 2 * (Number(item.style["padding"]) || 0)) : 0;
    if (need > 0 && Math.abs(need - item.bounds.height) > 0.5) ops.push({ op: "update_element", element_id: item.id, updates: { bounds: { ...item.bounds, height: need } } });
  }
  if (!ops.length) return;
  try {
    render(await api.post<State>("/edit", { ...version(), slide: model.slide.id, operations: ops, amend: true }));
  } catch { /* the box keeps its height until the next edit */ }
}
/** Apply an open crop and close the path tool, before leaving the slide or sending the deck anywhere. */
function finishTools(): void {
  if (keys.open()) keys.hide();
  void session?.finish(true);
  void crop.finish();
  paths.close();
}
function switchTo(id: string): Promise<void> {
  effects.stop();
  finishTools();
  void edit();
  return enqueue(async () => render(await api.get<State>("/document", { slide: id })));
}
function setSelection(ids: string[]): void {
  void edit();
  resetSelection(ids);
  paintSelection();
}
/** A new slide follows the open one's design: after a title, divider or closing slide it is a "Title and content" slide. */
function layoutForNext(): string | undefined {
  const now = model.layouts.find((l) => l.id === model.slide.layout_id);
  if (!now?.template) return undefined;
  const wanted = ["title", "section", "closing", "full-image", "summary"].includes(now.role ?? "") ? "content" : now.role;
  return model.layouts.find((l) => l.template === now.template && l.role === wanted)?.id ?? now.id;
}
const addSlide = (duplicate: boolean) => edit(
  [{ op: duplicate ? "duplicate_slide" : "add_slide", slide_id: duplicate ? model.slide.id : crypto.randomUUID(), index: model.slides.findIndex((s) => s.id === model.slide.id) + 1,
     ...(duplicate ? {} : { layout_id: layoutForNext() }) }],
  { select_added_slide: true }, [],
);
/** A text box: half the slide wide, one line tall, growing as it is typed into. The words are typed straight into it. */
async function addTextBox(at?: { x: number; y: number }, slide?: string): Promise<void> {
  if (keys.recording()) return message("Exit keyframe editing to add a text box.", true);
  if (slide && slide !== model.slide.id) await switchTo(slide);
  const id = crypto.randomUUID(), canvas = model.scene.canvas, width = coord(canvas.width * 0.5), height = coord(canvas.height * 0.08);
  const x = coord(Math.max(0, Math.min(canvas.width - width, at ? at.x - width / 2 : canvas.width * 0.1)));
  const y = coord(Math.max(0, Math.min(canvas.height - height, at ? at.y : canvas.height * 0.12)));
  await edit([{
    op: "insert_object", slide_id: model.slide.id, element_id: id, kind: "text", bounds: { x, y, width, height },
    name: "Text " + (model.slide.elements.length + 1), text: "", style: { text_fit: "grow" },
  }], {}, [id]);
  fresh = id;
  editText();
}
async function addObject(kind: "text" | "shape"): Promise<void> {
  if (kind === "text") return addTextBox();
  const id = crypto.randomUUID(), canvas = model.scene.canvas, isText = false;
  const bounds = { x: coord(canvas.width * 0.1), y: coord(canvas.height * 0.12), width: coord(canvas.width * (isText ? 0.65 : 0.26)), height: coord(canvas.height * 0.22) };
  await edit([{
    op: "insert_object", slide_id: model.slide.id, element_id: id, kind, bounds,
    name: (isText ? "Text " : "Shape ") + (model.slide.elements.length + 1), text: isText ? "Your text" : "", style: isText ? {} : { fill: "@accent2" },
  }], {}, [id]);
}
const arrange = (attrs: Op) => edit([{ op: "arrange_elements", slide_id: model.slide.id, element_ids: [...selection], ...attrs }]);
const removeObjects = () => edit(chosen().map((o) => ({ op: "remove_element", element_id: o.id })), {}, []);
function history(action: "undo" | "redo"): Promise<void> {
  void edit();
  return edit([], { action });
}
const group = () => (canGroup(chosen()) ? edit([{ op: "group_elements", slide_id: model.slide.id, element_ids: [...selection], group_id: crypto.randomUUID() }]) : undefined);
const ungroup = () => (canUngroup(chosen()) ? edit([{ op: "ungroup_elements", slide_id: model.slide.id, element_ids: [...selection] }]) : undefined);

/* ------------------------------------------------------------------ files and the show */
function downloadCopy(): Promise<void> {
  void session?.finish(true);
  void edit();
  return enqueue(async()=>{
    const result=await api.download("/download",version());
    saveBlob(result.blob,result.filename);
  });
}
function present(current: boolean, detached=false): Promise<void> {
  const popup=detached?window.open("about:blank","spt-present-"+model.generation):null;
  if(detached&&!popup){message("Allow pop-ups to present in a separate window.",true);return chain;}
  const view=tabsView();
  finishTools();
  audio.stop();
  void edit();
  return enqueue(async () => {
    await api.post("/show/start", { ...version(), slide: current ? model.slide.id : null, reduced_motion: input("reduce").checked });
    await createClient({slug:"spt"}).post("/workspace",{generation:model.generation,view});
    if(popup){popup.location.replace("/present.html?sid="+model.generation+"&window=1");return;}
    sessionStorage.setItem("spt-show",model.generation);
    navigating = true;
    location.assign("/present.html");
  });
}
function insertImage(): void {
  const file = h("input", { type: "file", id: "imageFile", accept });
  const alt = h("input", { type: "text", id: "imageDescription", attrs: { maxlength: 2000 } });
  openDialog<true>({
    title: "Insert image", size: "narrow", body: [labelled("Image file", file), labelled("Alt text", alt, { hint: "Describe the picture for people who cannot see it." })],
    actions: [{ label: "Insert image", kind: "primary", run: async (): Promise<true> => {
      const picked = file.files?.[0];
      if (!picked || !alt.value.trim()) throw Error("Choose a picture and describe it.");
      await edit();
      const entry = await api.upload<{id:string}>("/uploads"+queryString({name:picked.name,alt:alt.value}),picked);
      // A picture goes into the slide's empty picture placeholder: the one selected, or the only one there is.
      const frames = model.scene.commands.filter((c) => c.placeholder?.role === "image" && c.placeholder.empty && !c.master);
      const frame = frames.find((c) => selection.has(c.id)) ?? (frames.length === 1 ? frames[0] : undefined);
      const next = await api.post<State>("/uploads/insert",{...version(),slide:model.slide.id,ids:[entry.id],alt:alt.value.trim(),...(frame ? {placeholder:frame.id} : {})});
      assets.refresh();
      resetSelection(next.selected_objects);
      render(next);
      message("Image inserted");
      return true;
    } }],
  });
}

/* ------------------------------------------------------------------ appearance and menu */
function setAppearance(next: Appearance): void {
  appearance = next;
  applyAppearance(appearance, "soft");
  theme.paint();
  void api.post("/appearance", appearance).catch((e: unknown) => message(friendly(e), true));
}
const theme = themeToggle((dark) => setAppearance({ ...appearance, theme: dark ? "dark" : "light" }));
function settings(): void {
  openDialog<true>({
    title: "Settings", body: appearanceControls(appearance, setAppearance), noCancel: true,
    actions: [{ label: "Done", kind: "primary", run: () => true }],
  });
}
function shortcuts(): void {
  const rows = [["F5 / Shift+F5", "Present from the start / this slide"], ["Ctrl+S", "Save .spt"], ["Ctrl+Z / Ctrl+Y", "Undo / redo"],
    ["Ctrl+C / X / V", "Copy, cut and paste objects or slides"], ["Ctrl+D", "Duplicate"], ["Ctrl+A", "Select everything on the slide"],
    ["Arrows", "Move the selection 1 pt (Shift: 10 pt), with the slide focused"], ["Delete", "Delete the selection, or the focused thumbnail"],
    ["Shift+click", "Select several objects"], ["Drag on empty slide", "Select everything inside the box"], ["Ctrl+G / Ctrl+Shift+G", "Group / ungroup"],
    ["F2", "Edit selected text or shape"], ["Double-click in a group", "Select one object of the group"], ["Alt while dragging", "Ignore the grid and snap lines"],
    ["Drag a handle", "Resize (Shift keeps or frees the proportions, Alt ignores the grid and lines)"],
    ["Alt+Up / Down", "Move the focused slide"], ["Right-click", "Slide and object menus"]];
  openDialog<true>({
    title: "Keyboard shortcuts", noCancel: true, body: rows.map(([keys, what]) => h("div", { class: "row" }, h("kbd", { text: keys! }), h("span", { class: "grow", text: what! }))),
    actions: [{ label: "Close", kind: "primary", run: () => true }],
  });
}

/* ------------------------------------------------------------------ the editor's parts */
const editor: Editor = {
  get model() { return model; },
  get snapping() { return snaps; },
  asset: path=>"/api/docs/"+model.generation+path,
  get api(){return api;}, surface, selection, chosen, version, edit, enqueue, render, paintSelection, redraw, message, switchTo, addTextBox,
  select: resetSelection,
  slidePicks: () => slides.picks(),
  templatesChanged: () => tpl.picked(),
  get draft() { return log; },
};
const journal = recovery(editor,(state,note)=>tabs.adopt(state,note),()=>drafts.size>0 || Boolean(inline) || log.count()>0,state=>tabs.update(state),()=>pending+log.count());
const log = draftLog(editor, { recovered: (note) => { journal.note("Draft recovered"); message(note); }, changed: markDirty, homeOpen: () => homePage.visible() });
const assets = uploads(editor,finishTools);
let inline: HTMLElement | null = null;
let session: ReturnType<typeof richText> | null = null;     // the box being typed into, so a switch or a save can finish it first
let fresh = "";   // a text box just made: it goes again if it is left empty
/** Type into a text box or a shape right where it sits on the slide. */
function editText() {
  const item=chosen()[0];
  if (!item || item.locked || selection.size!==1 || inline || !["text","shape"].includes(item.kind)) return;
  // An empty picture frame takes a picture, not words.
  if (item.placeholder?.role==="image" && model.scene.commands.some(c=>c.id===item.id && c.placeholder?.empty)) return insertImage();
  if (keys.recording()) return message("Exit keyframe editing to change the words.",true);
  const object = surface.querySelector<SVGGElement>('[data-object="'+CSS.escape(item.id)+'"]');
  if (!object) return;
  const isNew = fresh === item.id;
  const style = model.scene.commands.find(c=>c.id===item.id)!.style;
  fresh = "";
  session = richText(editor, {
    item, object, style, isNew, grows: item.kind==="text" && style.text_fit==="grow", markDirty,
    onEnd: ({toField}) => { inline=null; session=null; paintSelection(); if (!toField) surface.focus(); markDirty(); },
  });
  inline = session.root;
  canvas.handles();   // none while the box is typed into
}
const finder = findReplace(editor);
const shapesTool = shapeTool(editor, coord);
const dataTools = dataTool(editor, coord);
const styleTool = stylePanel(editor, $("styleTools"));
const layers = layersPanel(editor, $("layers"), { search: input("layerSearch"), isolate: button("layerIsolate"), note: $("layerNote") }, setSelection);
const copies = clipboard(editor);
const slides = slideList(editor, $("slideList"), copies);
const audio = sounds(editor);
const shares = sharing(editor, () => agents.beforeSharing());
const effects = motion(editor, { soundFor: audio.forEffect, editPath: (id) => { resetSelection([id]); paintSelection(); void editPath(); } });
const crop = cropping(editor);
const snaps = snapping(editor,()=>keys.scene());
const guides = marginLines(editor);
const paths = motionPath(editor, {
  preview: () => effects.preview(),
  stopPreview: () => effects.stop(),
  showPanel: (open) => {
    $("pathSection").hidden = !open;
    if (!open) return;
    right.setOpen(true);
    $<HTMLDetailsElement>("pathSection").open = true;
    $("pathSection").scrollIntoView({ block: "start" });
  },
});
const keys = timeline(editor,finishTools,()=>effects.stop(),()=>{guides.paint();canvas.handles();},()=>void editPath());
function cropPicture(): Promise<void> {
  if (keys.open()) keys.hide();
  paths.close();
  return crop.open();
}
async function editPath(): Promise<void> {
  if (keys.open()) keys.hide();
  await crop.finish();
  await paths.open();
}
const canvas = stage(editor, {
  copies,
  settle: () => effects.stop(),
  editText,
  addEffectTo: () => reveal("animations", "effect"),
  overlay: () => Boolean(inline) || crop.paint() || paths.paint() || keys.paint(),   // the box is being typed into: no handles
  activeScene: () => keys.scene(),
  cropPicture: () => void cropPicture(),
  editPath: () => void editPath(),
  addGuide: guides.add,
  grabLine: (e) => guides.grab(e),
  grouping: { can: () => canGroup(chosen()), canUndo: () => canUngroup(chosen()), group: () => void group(), ungroup: () => void ungroup() },
});
const agentPanels=new Map<string,{output:HTMLElement;agent:ReturnType<typeof assistant>;language:string;scope:string}>();
let agents:ReturnType<typeof assistant>;
const viewport=document.querySelector<HTMLElement>(".canvas-wrap")!;
function tabsView():View {
  return {slide:model.slide.id,selection:[...selection],zoom:numeric("zoom"),left:Math.max(0,viewport.scrollLeft),
    top:Math.max(0,viewport.scrollTop),...keys.view()};
}
function mount(next:State,view:View){
  if(model&&keys.open())keys.hide();
  const old=agentPanels.get(model?.generation);
  if(old){old.language=select("proofLanguage").value;old.scope=select("reviewScope").value;}
  const id=next.generation;
  let panel=agentPanels.get(id);
  if(!panel){
    const output=h("div",{class:"rbody",id:"assistantOutput",attrs:{"aria-live":"polite"}});
    const agent=assistant(editor,{output,language:select("proofLanguage"),scope:select("reviewScope"),finishTools,
      show:()=>{if(model?.generation!==id)return;right.setOpen(true);$<HTMLDetailsElement>("assistantSection").open=true;
        $("assistantSection").scrollIntoView({block:"start"});}});
    panel={output,agent,language:"en",scope:"deck"};
    agentPanels.set(id,panel);
  }
  $("assistantOutput").replaceWith(panel.output);agents=panel.agent;
  select("proofLanguage").value=panel.language;select("reviewScope").value=panel.scope;
  api=clientFor(id);
  setAssetSource(asset=>"/api/docs/"+id+"/images/"+asset);
  audio.stop();snaps.clear();drafts.clear();fresh="";
  resetSelection(view.selection||[]);
  zoom(view.zoom||100);
  render(next);keys.restore(view);
  viewport.scrollLeft=view.left||0;viewport.scrollTop=view.top||0;
  journal.use(next.tab.save);
}
const tabs=documentTabs(editor,{
  capture:tabsView, mount, finish:async()=>{
    const failures=editFailure;
    void session?.finish(true);await crop.finish();paths.close();effects.stop();
    await edit();
    await log.flush();
    return failures===editFailure;
  },
  busy:()=>canvas.busy()||guides.busy(),
  release:id=>{agentPanels.get(id)?.agent.reset();agentPanels.delete(id);},
  queue:task=>enqueue(async()=>{
    if(drafts.size||inline)throw Error("Finish the current edit before switching presentations.");
    const panels=document.querySelectorAll<HTMLElement>(".app-work, #slidesPanel, #formatPanel, .ribbon-panel");
    panels.forEach(el=>el.inert=true);
    try{await task();}finally{panels.forEach(el=>el.inert=false);}
  }),
});
ribbon(document.querySelector<HTMLElement>(".app-ribbon")!);
const tpl = templates(editor, { adopt: (state, note) => tabs.adopt(state, note) });
const homePage = home(editor, {
  tabs: { create: () => tabs.create(), adopt: (state, note) => tabs.adopt(state, note), select: (id) => tabs.select(id) },
  log, openFiles: () => input("fileOpen").click(),
  templates: () => { left.setOpen(true); $("paneTemplates").click(); },
});
$("deckTabs").addEventListener("click", () => homePage.hide(), true);   // choosing a tab leaves Home
$("fileOpen").addEventListener("change", () => homePage.hide());
/** Open the format panel at a section and put the cursor in one of its fields. */
function reveal(section: string, id: string): void {
  right.setOpen(true);
  $<HTMLDetailsElement>(section).open = true;
  $(id).focus();
  if (id === "objectText") input(id).select();
}

/* ------------------------------------------------------------------ wiring */
const on = (id: string, run: () => unknown) => { $(id).onclick = () => void run(); };
on("fromDocument", () => agents.fromDocument());
on("reviewAll", () => agents.all());
on("slideChecks", () => agents.slides());
on("agentStatus", () => agents.status());
on("proofread", () => agents.proofread());
on("privacyCheck", () => agents.privacy());
on("agentChanges", () => agents.history());
on("addSlide", () => addSlide(false));
on("duplicateSlide", () => addSlide(true));
on("removeSlide", () => edit([{ op: "remove_slide", slide_id: model.slide.id }], {}, []));
on("moveMenu", () => {
  const at = model.slides.findIndex((s) => s.id === model.slide.id);
  openMenu($("moveMenu"), [
    { label: "Move up", icon: "chevron-up", disabled: at <= 0, run: () => void slides.shift(model.slide.id, -1) },
    { label: "Move down", icon: "chevron-down", disabled: at >= model.slides.length - 1, run: () => void slides.shift(model.slide.id, 1) },
  ], { label: "Move slide" });
});
on("copyObjects", () => copies.copyObjects());
on("paste", () => copies.paste());
on("insertText", () => addObject("text"));
on("findText", () => finder.show(true));
on("insertShape", () => void shapesTool.show());
on("insertImage", insertImage);
on("arrange", () => arrange({ axis: select("axis").value, mode: select("alignment").value }));
on("arrangeMenu", () => openMenu($("arrangeMenu"), [
  { label: "Bring to front", icon: "chevron-up", run: () => void arrange({ mode: "front" }) },
  { label: "Send to back", icon: "chevron-down", run: () => void arrange({ mode: "back" }) },
], { label: "Order" }));
on("deleteObject", removeObjects);
on("groupMenu", () => openMenu($("groupMenu"), [
  { label: "Group", icon: "grid", title: "Ctrl+G", disabled: !canGroup(chosen()), run: () => void group() },
  { label: "Ungroup", icon: "layout", title: "Ctrl+Shift+G", disabled: !canUngroup(chosen()), run: () => void ungroup() },
], { label: "Group" }));
on("undo", () => history("undo"));
on("redo", () => history("redo"));
on("saveDeck", () => tabs.save());
on("presentWindow",()=>present(false,true));
on("share", () => { finishTools(); return shares.open(); });
on("cropImage", () => (crop.isOpen() ? crop.finish() : cropPicture()));
on("cropImageField", cropPicture);
on("motionPath", () => (paths.isOpen() ? paths.close() : editPath()));
on("motionPathField", editPath);
on("present", () => present(false));
on("presentHere", () => present(true));
on("presentEye", () => present(true));
on("menu", () => openMenu($("menu"), [
  { label: "New", icon: "plus", run: () => void tabs.create() },
  { label: "Open", icon: "folder-open", run: () => input("fileOpen").click() },
  { label: "Save .spt", icon: "save", run: () => void tabs.save() },
  { label: "Save As…", run: () => void tabs.save(true) },
  { label: "Save all", icon:"save",run:()=>void tabs.saveAll() },
  { label: "Download", icon:"download",run:()=>void downloadCopy() },
  { label: "Reopen last closed", icon:"history",run:()=>void tabs.reopen() },
  { label: "Autosave", icon: "settings", run: journal.settings },
  { label: "Recover presentation", icon: "history", run: () => void journal.browse() },
  { label: "Share…", icon: "upload", run: () => { finishTools(); void shares.open(); } },
  { label: "Print…", icon: "file", run: () => { finishTools(); void shares.print(); } },
  "separator",
  { label: "Present from the start", icon: "play", run: () => void present(false) },
  "separator",
  { label: "Settings", icon: "settings", run: settings },
  { label: "Keyboard shortcuts", icon: "info", run: shortcuts },
], { label: "Main menu" }));
input("fileOpen").onchange = () => {
  const files = Array.from(input("fileOpen").files||[]);
  input("fileOpen").value = "";
  void tabs.open(files);
};
for (const el of document.querySelectorAll<HTMLInputElement>("[data-edit]")) {
  el.addEventListener("input", () => {
    drafts.add(el.id); markDirty();
    const slide = model.slide.id;
    log.put("fields:" + slide, () => {
      try {
        const ops = draftOperations();
        return ops.length ? { kind: "fields" as const, slide, ops, summary: "Unsaved changes in the format panel (" + [...drafts].slice(0, 3).join(", ") + ")" } : null;
      } catch { return null; }
    });
  });
  el.addEventListener("compositionstart", () => log.compose(true));
  el.addEventListener("compositionend", () => log.compose(false));
  el.addEventListener("change", () => { if (drafts.has(el.id)) void edit(); });
}
select("slidePick").onchange = () => void switchTo(select("slidePick").value);

guides.setUp();
input("showGrid").onchange = () => { if (model) redraw(); };
input("gridStep").onchange = () => { input("gridStep").value = String(gridStep()); if (model) redraw(); };
function zoom(value: number): void {
  input("zoom").value = String(value);
  surface.classList.toggle("zoomed", value !== 100);
  surface.style.setProperty("--zoom", value + "%");
  $("zoomValue").textContent = value === 100 ? "Fit" : value + "%";
}
input("zoom").oninput = () => zoom(numeric("zoom"));
on("zoomFit", () => zoom(100));
input("reduce").checked = matchMedia("(prefers-reduced-motion: reduce)").matches;
window.addEventListener("beforeunload", (e) => {
  if (dirty() && !navigating) {
    e.preventDefault();
    e.returnValue = "";
  }
});

/* ------------------------------------------------------------------ keyboard */
window.addEventListener("keydown", (e) => {
  if (!model) return;
  const mod = e.ctrlKey || e.metaKey, key = e.key.toLowerCase(), target = e.target as Element;
  if (target.closest("dialog, .menu")) return;
  if (mod && key === "s") { e.preventDefault(); void tabs.save(e.shiftKey); return; }
  if (homePage.visible()) return;       // Home is a view of the workspace: the editor's shortcuts wait behind it
  if (mod && (key === "f" || key === "h")) { e.preventDefault(); void finder.show(key === "h"); return; }
  if (e.key === "F5") { e.preventDefault(); void present(e.shiftKey); return; }
  if (target.closest("input, textarea, select")) return;
  if (mod && key === "g") { e.preventDefault(); void (e.shiftKey ? ungroup() : group()); return; }
  if (mod && (key === "z" || key === "y")) { e.preventDefault(); void history(key === "y" || e.shiftKey ? "redo" : "undo"); return; }
  const onSlide = target === (surface as Element) || target === document.body;
  if (onSlide && e.key==="F2") { e.preventDefault(); editText(); return; }
  if (onSlide && e.key==="Enter" && !mod && selection.size===1 && ["text","shape"].includes(chosen()[0]?.kind ?? "")) { e.preventDefault(); editText(); return; }
  if (mod && onSlide) {
    const run = ({
      c: () => copies.copyObjects(), x: () => (chosen().some((o) => o.locked) ? undefined : copies.copyObjects(true)),
      v: () => copies.paste(), d: () => copies.duplicateObjects(), a: () => setSelection(model.slide.object_ids),
    } as Record<string, () => unknown>)[key];
    if (run) { e.preventDefault(); void run(); }
    return;
  }
  if (target !== (surface as Element) || !selection.size) return;
  if (key === "delete" || key === "backspace") { e.preventDefault(); void removeObjects(); return; }
  const dir = ({ ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] } as Record<string, [number, number]>)[e.key];
  if (dir) {
    e.preventDefault();
    const step = e.shiftKey ? 10 : 1;
    void arrange({ mode: "move", dx: dir[0] * step, dy: dir[1] * step });
  }
});

/* ------------------------------------------------------------------ start */
const left = sidePanel($("slidesPanel")), right = sidePanel($("formatPanel"));
const narrow = matchMedia("(max-width: 850px)");
const fitPanels = () => { left.setOpen(!narrow.matches); right.setOpen(!narrow.matches); };
narrow.addEventListener("change", fitPanels);
if (narrow.matches) fitPanels();
ribbonTabs(document.querySelector<HTMLElement>(".ribbon-tabs")!);
$("themeSlot").replaceWith(theme.el);

async function start(): Promise<void> {
  const config = await api.get<{ save: SaveState; appearance: Partial<Appearance>; pictures: boolean; effects: EffectName[]; sounds: SoundName[]; formats: ShareFormat[] }>("/config");
  effects.setUp(config.effects);
  audio.setUp(config.sounds);
  shares.setUp(config.formats);
  paths.setUp();
  appearance = normaliseAppearance(config.appearance);
  applyAppearance(appearance, "soft");
  theme.paint();
  mountIcons(document, config.pictures);
  const warning=await tabs.start();
  const resumed = new URLSearchParams(location.search).has("resume");        // the show ended: go back to the project that was open
  if (resumed) window.history.replaceState(null, "", location.pathname);
  const goHome = config.save.settings.home && !config.save.settings.restore && !tabs.launched() && !resumed;   // a file named at launch opens at once
  journal.start(model.tab.save, goHome || resumed);    // Home lists what was recovered, so the recovery dialog stays away
  homePage.setStartup(config.save.settings.home);
  if (goHome) await homePage.show(); else if (!resumed) void log.offer();
  message(warning||(dirty()?"Changes in memory · Save .spt to keep a copy":"Ready"),Boolean(warning));
  window.dispatchEvent(new CustomEvent("slai:ready"));
}
start().catch((e: unknown) => {
  message(friendly(e), true);
  window.dispatchEvent(new CustomEvent("slai:startup-error", { detail: friendly(e) }));
});
