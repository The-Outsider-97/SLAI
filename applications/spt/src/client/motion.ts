/** Object effects and slide transitions: the Animation panel, the Transition tab's extras and their previews. */
import { h, replace } from "./kit.js";
import { openMorph, preceding, reduced, type Trial } from "./morph.js";
import { display, frameReader, draw, textOf, type Command, type Scene } from "./scene.js";
import { TRANSITIONS, transitionFrame } from "./transitions.js";
import { EASINGS } from "./path.js";
import type { Editor, Op, Track } from "./types.js";

export interface EffectName { name: string; label: string; category: "entrance" | "emphasis" | "exit"; text?: boolean }
const CATEGORIES = { entrance: "Entrance", emphasis: "Emphasis", exit: "Exit" } as const;
const WHEN: Record<string, string> = { "on-click": "On click", "with-previous": "With previous", "after-previous": "After previous", absolute: "On entry" };

const $ = <T extends HTMLElement = HTMLInputElement>(id: string): T => document.getElementById(id) as unknown as T;

export interface MotionOptions {
  /** The sound chooser shown on an effect. */
  soundFor(track: Track): HTMLElement;
  editPath(target: string): void;
}

export function motion(editor: Editor, options: MotionOptions) {
  const select = (id: string) => $<HTMLSelectElement>(id), input = (id: string) => $<HTMLInputElement>(id);
  const button = (id: string) => $<HTMLButtonElement>(id);
  let effects: EffectName[] = [];
  let editing: string | null = null;   // the first track of the effect whose timing is being changed
  let editingSlide = "";
  let playing = 0;

  const tracks = () => editor.model.slide.timeline.tracks.slice().sort((a, b) => (a.order || 0) - (b.order || 0));
  /** One row per effect: its first track and the ones that make up the rest of it. */
  function groups(): Track[][] {
    const rows: Track[][] = [];
    for (const track of tracks()) {
      const head = rows[rows.length - 1]?.[0];
      if (head && track.effect && track.trigger === "with-previous" && track.effect === head.effect && track.target_id === head.target_id &&
          rows[rows.length - 1]!.every((t) => t.property !== track.property)) rows[rows.length - 1]!.push(track);
      else rows.push([track]);
    }
    return rows;
  }
  /** Tracks from other tools carry no effect name; a plain fade is still recognised. */
  function labelOf(t: Track): string {
    const fade = t.property === "opacity" && t.keyframes ? Number(t.keyframes[t.keyframes.length - 1]!.value) - Number(t.keyframes[0]!.value) : 0;
    if (t.morph) return "Morph → "+(editor.model.slide.elements.find(o=>o.id===t.morph!.to)?.name || "Object");
    if (t.effect === "path") return "Motion path";
    return effects.find((e) => e.name === t.effect)?.label ?? t.effect ?? (fade > 0 ? "Fade in" : fade < 0 ? "Fade out" : t.property);
  }

  const hasText = (o: { kind: string; payload: any }) => ["text", "shape"].includes(o.kind) && Boolean(o.payload.paragraphs);
  let suggested = "";   // the length given to the last typing effect chosen, until the person changes it
  function offer(): void {
    const targets = editor.chosen();
    const typing = !editing && Boolean(effects.find((e) => e.name === select("effect").value)?.text);
    const noText = typing && targets.length > 0 && !targets.every(hasText);
    button("addEffect").disabled = !editing && (!targets.length || targets.some((o) => o.locked) || noText);
    $("effectColorRow").hidden = Boolean(editing) || select("effect").value !== "color";
    $("effectHint").hidden = Boolean(editing || (targets.length && !noText));
    $("effectHint").textContent = noText ? "Typing works on a text box, or a shape with text." : "Select one or more objects to give them an effect.";
  }
  /** Typing takes about as long as it takes to read: a sensible time for the words in the first chosen box. */
  function suggestTime(): void {
    const typing = effects.find((e) => e.name === select("effect").value)?.text;
    const first = editor.chosen().find(hasText);
    const words = first ? (textOf(first.payload).match(/\S+/g) || []).length : 0;
    const wanted = typing ? String(Math.min(30, Math.max(0.5, Math.round(words * 3) / 10))) : ".4";
    if (typing || input("duration").value === suggested) input("duration").value = wanted;
    suggested = typing ? wanted : "";
  }

  function save(list: Track[][]): Promise<void> {
    return editor.edit([{ op: "set_animation_sequence", slide_id: editor.model.slide.id, tracks: list.flat().map((t, i) => ({ ...t, order: i })) }]);
  }
  function change(index: number, direction: number): Promise<void> {
    const list = groups();
    if (direction === 0) list.splice(index, 1);
    else [list[index], list[index + direction]] = [list[index + direction]!, list[index]!];
    return save(list);
  }

  /** Tick to have an effect play at the same time as the one listed above it. */
  function together(index: number, head: Track): HTMLElement {
    const box = h("input", { type: "checkbox", checked: head.trigger === "with-previous" });
    box.onchange = () => {
      const list = groups();
      list[index] = list[index]!.map((t, j) => (j ? t : { ...t, trigger: box.checked ? "with-previous" : "on-click" }));
      void save(list);
    };
    return h("label", { class: "together" }, box, h("span", { text: "Same time as the one above" }));
  }

  function render(): void {
    const slide = editor.model.slide;
    if (editingSlide !== slide.id || !slide.timeline.tracks.some((t) => t.id === editing)) editing = null;
    editingSlide = slide.id;
    const rows = groups();
    button("addEffect").textContent = editing ? "Save timing" : "Add effect";
    select("effectEasing").options[0]!.text = editing ? "Keep as it is" : "As designed";
    select("effect").disabled = Boolean(editing);
    $("cancelTiming").hidden = !editing;
    button("previewEffects").disabled = !rows.length;
    replace($("tracks"), ...rows.map((group, i) => {
      const head = group[0]!;
      const target = slide.elements.find((o) => o.id === head.target_id);
      const action = (text: string, label: string, run: () => void, disabled = false) =>
        h("button", { class: "btn small ghost", type: "button", text, disabled, attrs: { "aria-label": label }, on: { click: run } });
      return h("li", {},
        h("div", { text: `${i + 1}. ${target?.name ?? "Object"} · ${labelOf(head)} · ${WHEN[head.trigger || "absolute"]}` }),
        action("↑", "Move effect earlier", () => void change(i, -1), i === 0),
        action("↓", "Move effect later", () => void change(i, 1), i === rows.length - 1),
        i ? together(i, head) : "",
        head.morph ? action("Edit morph", "Edit morph", ()=>void openMorph(editor,"object",head)) :
        head.effect === "path" ? action("Edit path", "Edit motion path", () => options.editPath(head.target_id)) : action("Timing", "Timing", () => {
          editing = head.id;
          select("trigger").value = head.trigger || "absolute";
          input("duration").value = String(head.duration ?? 1);
          input("delay").value = String(head.delay ?? 0);
          input("effectRepeat").value = String(head.repeat ?? 1);
          select("effectEasing").value = "";
          render();
          select("trigger").focus();
        }),
        action("Remove", "Remove effect", () => void change(i, 0)),
        options.soundFor(head));
    }));
    offer();
  }

  async function submit(): Promise<void> {
    const trigger = select("trigger").value, duration = Number(input("duration").value), delay = Number(input("delay").value);
    const easing = select("effectEasing").value, repeat = Math.min(1000, Math.max(1, Math.round(Number(input("effectRepeat").value) || 1)));
    if (editing) {
      const list = groups().map((group) => group[0]!.id !== editing ? group : group.map((t, i) => {
        const next: Track = { ...t, duration, trigger: i === 0 ? trigger : "with-previous", delay: i === 0 ? delay : 0 };
        if (easing && t.easing !== "step") next.easing = easing;
        if (repeat > 1) next.repeat = repeat;
        else delete next.repeat;
        return next;
      }));
      editing = null;
      await save(list);
      render();
      return;
    }
    const effect = select("effect").value, slide = editor.model.slide.id;
    // Several objects move together: the first starts as chosen and the others start with it.
    await editor.edit(editor.chosen().map((o, i): Op => ({
      op: "add_effect", slide_id: slide, element_id: o.id, effect, duration, color: input("effectColor").value, easing, repeat,
      trigger: i === 0 ? trigger : "with-previous", delay: i === 0 ? delay : 0,
    })));
  }

  /** Stop a preview and show the slide as it is again. */
  function stop(): void {
    if (!playing) return;
    cancelAnimationFrame(playing);
    playing = 0;
    editor.redraw();
  }
  /** Call `frame` with the seconds gone by until it returns false. */
  function play(frame: (seconds: number) => boolean): void {
    stop();
    const started = performance.now();
    const tick = (now: number) => {
      if (frame(Math.max(0, (now - started) / 1000))) playing = requestAnimationFrame(tick);
      else { playing = 0; editor.redraw(); }
    };
    playing = requestAnimationFrame(tick);
  }

  async function previewEffects(): Promise<void> {
    await editor.edit();
    await editor.enqueue(async () => {
      const base = editor.model.scene, id = editor.model.slide.id;
      const result = await editor.api.get<{ step: number; frames: Partial<Command>[][] }>(`/previews/${id}/motion`, {...editor.version(),reduce:reduced()});
      const known = new Map(base.commands.map((c) => [c.id, c]));
      play((seconds) => {
        if (editor.model.scene !== base) return false;
        const index = Math.floor(seconds / result.step);
        const frame = result.frames[Math.min(index, result.frames.length - 1)]!;
        const commands = frame.map((part) => ({ ...known.get(part.id!)!, reveal: undefined, ...part }) as Command)
          .filter((c) => c.payload);
        display(editor.surface, { ...base, commands });
        return index < result.frames.length + Math.round(0.6 / result.step);   // hold the last frame briefly
      });
    });
  }

  async function previewTransition(): Promise<void> {
    await editor.edit();
    await editor.enqueue(async () => {
      const model = editor.model, { kind, duration, direction } = model.slide.transition;
      if (kind === "cut") return editor.message("This slide has no transition to preview.");
      const before = preceding(model);
      if (kind==="morph" && !before) return editor.message("Choose the source slide in Morph pairs to preview a branch.");
      const outgoing: Scene = before ? await editor.api.get<Scene>("/previews/" + before.id, editor.version())
        : { canvas: model.scene.canvas, background: { fill: "#000000" }, commands: [] };
      if (kind==="morph") {
        const sample=await editor.api.post<Trial>("/previews/morph",{...editor.version(),source:before!.id,
          destination:model.slide.id,route:true,duration,options:model.slide.transition.morph||{}});
        const read=frameReader(outgoing,model.scene);
        if(sample.messages.length)editor.message("Fallback · "+sample.messages.join(" "));
        else if(sample.matches?.reason)editor.message(sample.matches.reason);
        let last=-1;
        play(seconds=>{
          if(editor.model!==model)return false;
          const u=reduced()?1:Math.min(1,seconds/duration);
          const index=Math.round(u*(sample.frames.length-1));
          if(last!==index)display(editor.surface,read(sample.frames[index]));
          last=index;
          return seconds<duration+.45;
        });
        return;
      }
      const { width, height } = model.scene.canvas;
      play((seconds) => {
        const p = seconds / Math.max(duration, 0.01);
        if (editor.model !== model) return false;
        editor.surface.replaceChildren(...transitionFrame(draw(model.scene), draw(outgoing), kind, direction || "left", p, width, height));
        return p < 1.4;
      });
    });
  }

  function offerDirection(): void {
    select("direction").disabled = !TRANSITIONS.find((t) => t[0] === select("transition").value)?.[2];
  }
  function applyToAll(): Promise<void> {
    void editor.edit();
    return editor.edit(() => editor.model.slides.map((s) => {
      const current=editor.model.slide.transition;
      if(current.kind!=="morph" || s.id===editor.model.slide.id) return {op:"set_transition",slide_id:s.id,transition:current};
      const {links,exclude,anchors,poses,signature,...shared}=current.morph||{};
      return {op:"set_transition",slide_id:s.id,transition:{...current,morph:shared}};
    }));
  }

  function setUp(catalog: EffectName[]): void {
    effects = catalog;
    replace(select("effect"), ...Object.entries(CATEGORIES).map(([category, label]) =>
      h("optgroup", { attrs: { label } }, ...catalog.filter((e) => e.category === category).map((e) => new Option(e.label, e.name)))));
    select("effect").value = "fade-in";
    replace(select("effectEasing"), new Option("As designed", ""), ...EASINGS.filter(([v])=>v!=="custom").map(([value, text]) => new Option(text, value)));
    replace(select("transition"), ...TRANSITIONS.map(([value, label]) => new Option(label, value)));
    select("effect").onchange = () => { if (!editing) suggestTime(); offer(); };
    select("transition").addEventListener("change", offerDirection);
    $<HTMLFormElement>("animationForm").onsubmit = (e) => { e.preventDefault(); void submit(); };
    button("cancelTiming").onclick = () => { editing = null; render(); };
    button("timeMorph").onclick=button("createMorph").onclick=button("panelMorph").onclick=()=>void openMorph(editor);
    button("morphPairs").onclick=()=>void openMorph(editor,"route");
    button("linkMorph").onclick=()=>void openMorph(editor,"link");
    button("previewEffects").onclick = () => void previewEffects();
    button("previewTransition").onclick = () => void previewTransition();
    button("transitionAll").onclick = () => void applyToAll();
  }
  return { setUp, render, offer, offerDirection, stop, preview: () => void previewEffects() };
}
