/** The slide thumbnails on the left: click to open, drag to reorder, right-click (or the menu key) for the slide menu. */
import type { Clipboard } from "./clipboard.js";
import { confirmDialog, h, openMenu, promptDialog } from "./kit.js";
import { display, type Scene } from "./scene.js";
import { roleName } from "./templates.js";
import type { Editor, SlideRef } from "./types.js";

const MIME = "application/x-spt-slide";

export function slideList(editor: Editor, list: HTMLElement, copies: Clipboard) {
  const previews = new Map<string, Scene>();
  let previewRevision = "";
  let observer: IntersectionObserver | undefined;
  let queue: SVGSVGElement[] = [];
  let loading = 0;
  const signature = () => editor.model.generation + "/" + editor.model.revision;
  const position = (id: string) => editor.model.slides.findIndex((s) => s.id === id);
  const slideOf = (id: string) => editor.model.slides[position(id)];
  /** Slides picked with Ctrl/Cmd or Shift click, for actions on several slides (a layout, a template). */
  const picked = new Set<string>();
  let anchor = "";
  const picks = (): string[] => {
    const ids = editor.model.slides.map((s) => s.id).filter((id) => picked.has(id));
    return ids.length > 1 ? ids : [editor.model.slide.id];
  };
  function pick(id: string, event: MouseEvent): boolean {
    if (!(event.ctrlKey || event.metaKey || event.shiftKey)) { picked.clear(); anchor = id; return false; }
    const order = editor.model.slides.map((s) => s.id);
    if (event.shiftKey) {
      const [a, b] = [order.indexOf(anchor || editor.model.slide.id), order.indexOf(id)].sort((x, y) => x - y);
      picked.clear();
      for (const slide of order.slice(a, b! + 1)) picked.add(slide);
    } else {
      if (!picked.size) picked.add(editor.model.slide.id);
      if (picked.has(id)) picked.delete(id); else picked.add(id);
      anchor = id;
    }
    return true;
  }

  async function load(): Promise<void> {
    while (loading < 2 && queue.length) {
      const node = queue.shift()!;
      const id = node.dataset["slide"]!;
      if (!node.isConnected) continue;
      const revision = signature();
      loading++;
      editor.api.get<Scene>("/previews/" + id, editor.version())
        .then((scene) => {
          if (revision !== signature() || !node.isConnected) return;
          if (previews.size >= 32) previews.delete(previews.keys().next().value!);
          previews.set(id, scene);
          display(node, scene);
        })
        .catch(() => { /* The slide title is always there when a preview is stale. */ })
        .finally(() => { loading--; void load(); });
    }
  }

  /** Put `id` before or after `target`. Worked out when sent, so it follows moves queued before it. */
  function move(id: string, target: string, after: boolean): Promise<void> {
    if (id === target) return Promise.resolve();
    return editor.edit(() => {
      const order = editor.model.slides.map((s) => s.id).filter((s) => s !== id);
      const at = order.indexOf(target);
      if (at < 0) throw Error("That slide no longer exists.");
      order.splice(at + (after ? 1 : 0), 0, id);
      return [{ op: "reorder_slides", slide_order: order }];
    });
  }
  function shift(id: string, delta: number): Promise<void> {
    const other = editor.model.slides[position(id) + delta];
    return other ? move(id, other.id, delta > 0) : Promise.resolve();
  }

  const remove = (slide: SlideRef) => editor.edit([{ op: "remove_slide", slide_id: slide.id, unlink: true }]);
  const hide = (slide: SlideRef) => editor.edit([{ op: "update_slide", slide_id: slide.id, updates: { hidden: !slide.hidden } }]);
  const duplicate = (slide: SlideRef) => editor.edit(
    [{ op: "duplicate_slide", slide_id: slide.id, index: position(slide.id) + 1 }], { select_added_slide: true }, []);
  async function rename(slide: SlideRef): Promise<void> {
    const title = await promptDialog({ title: "Rename slide", label: "Slide title", value: slide.title, maxLength: 250, confirmLabel: "Rename" });
    if (title?.trim()) await editor.edit([{ op: "update_slide", slide_id: slide.id, updates: { title: title.trim() } }]);
  }
  /** A cut or deleted slide can be undone, but ask first when there is only one: a deck always keeps a slide. */
  const onlyOne = () => editor.model.slides.length <= 1;

  function menu(slide: SlideRef, anchor: HTMLElement, at?: { x: number; y: number }): void {
    const clip = editor.model.clipboard;
    openMenu(anchor, [
      { label: "Cut", icon: "cut", disabled: onlyOne(), run: () => void copies.copySlide(slide.id, true) },
      { label: "Copy", icon: "copy", run: () => void copies.copySlide(slide.id) },
      { label: "Copy slides together…", icon:"copy", run:()=>void copies.copySlides(slide.id) },
      { label: "Copy its contents", icon: "copy", run: () => void copies.copyContents(slide.id) },
      { label: clip?.kind === "elements" ? `Paste ${clip.label} here` : "Paste after", icon: "paste", disabled: !clip, run: () => void copies.paste(slide.id) },
      "separator",
      { label: "Text box", icon: "edit", run: () => void editor.addTextBox(undefined, slide.id) },
      { label: "Duplicate", icon: "duplicate", run: () => void duplicate(slide) },
      { label: "Rename…", icon: "edit", run: () => void rename(slide) },
      { label: slide.hidden ? "Show in slide show" : "Hide", icon: "eye", run: () => void hide(slide) },
      "separator",
      { label: "Delete", icon: "trash", danger: true, disabled: onlyOne(), run: () => void remove(slide) },
    ], { label: "Slide menu", ...(at ? { at } : {}) });
  }

  const marks = () => {
    for (const li of list.querySelectorAll("li")) li.classList.remove("drop-before", "drop-after");
  };
  const below = (event: DragEvent, li: Element) => {
    const box = li.getBoundingClientRect();
    return event.clientY > box.top + box.height / 2;
  };
  list.addEventListener("dragstart", (event) => {
    const li = (event.target as Element).closest<HTMLElement>("li[data-slide]");
    if (!li || !event.dataTransfer) return;
    event.dataTransfer.setData(MIME, li.dataset["slide"]!);
    event.dataTransfer.effectAllowed = "move";
    li.classList.add("dragging");
  });
  list.addEventListener("dragend", () => {
    marks();
    for (const li of list.querySelectorAll(".dragging")) li.classList.remove("dragging");
  });
  list.addEventListener("dragover", (event) => {
    if (!event.dataTransfer?.types.includes(MIME)) return;
    event.preventDefault();
    marks();
    const li = (event.target as Element).closest("li") ?? list.lastElementChild;
    li?.classList.add((event.target as Element).closest("li") && !below(event, li) ? "drop-before" : "drop-after");
  });
  list.addEventListener("dragleave", (event) => {
    if (!list.contains(event.relatedTarget as Node | null)) marks();
  });
  list.addEventListener("drop", (event) => {
    const id = event.dataTransfer?.getData(MIME);
    if (!id) return;
    event.preventDefault();
    marks();
    const over = (event.target as Element).closest<HTMLElement>("li[data-slide]");
    const li = over ?? (list.lastElementChild as HTMLElement | null);
    if (li) void move(id, li.dataset["slide"]!, over ? below(event, over) : true);
  });
  list.addEventListener("contextmenu", (event) => {
    const li = (event.target as Element).closest<HTMLElement>("li[data-slide]");
    const slide = li && slideOf(li.dataset["slide"]!);
    if (!slide) return;
    event.preventDefault();
    const button = li.querySelector("button")!;
    // The menu key and Shift+F10 give no pointer position: open the menu under the thumbnail.
    menu(slide, button, event.clientX || event.clientY ? { x: event.clientX, y: event.clientY } : undefined);
  });
  list.addEventListener("keydown", (event) => {
    const li = (event.target as Element).closest<HTMLElement>("li[data-slide]");
    const slide = li && slideOf(li.dataset["slide"]!);
    if (!slide) return;
    const mod = event.ctrlKey || event.metaKey, key = event.key.toLowerCase();
    let run: (() => unknown) | null = null;
    if (mod && key === "c") run = () => copies.copySlide(slide.id);
    else if (mod && key === "x") run = () => (onlyOne() ? undefined : copies.copySlide(slide.id, true));
    else if (mod && key === "v") run = () => copies.paste(slide.id);
    else if (mod && key === "d") run = () => duplicate(slide);
    else if (key === "delete" || key === "backspace") run = () => (onlyOne() ? undefined : remove(slide));
    else if (key === "f2") run = () => rename(slide);
    else if (event.altKey && key === "arrowup") run = () => shift(slide.id, -1);
    else if (event.altKey && key === "arrowdown") run = () => shift(slide.id, 1);
    else if (key === "arrowup" || key === "arrowdown") {
      run = () => {
        const next = editor.model.slides[position(slide.id) + (key === "arrowup" ? -1 : 1)];
        return next && editor.switchTo(next.id);
      };
    }
    if (!run) return;
    event.preventDefault();
    event.stopPropagation();
    void run();
  });

  const tag = (slide: SlideRef): Node | null => {
    const name = slide.role && !["content", "blank"].includes(slide.role) ? roleName(slide.role) : "";
    return name ? h("span", { class: "role-tag", text: name, attrs: { title: "This slide's layout role" } }) : null;
  };
  function paintPicks(): void {
    for (const li of list.querySelectorAll<HTMLElement>("li[data-slide]")) li.classList.toggle("picked", picked.has(li.dataset["slide"]!));
  }

  function render(label: (slide: SlideRef, index: number) => string): void {
    observer?.disconnect();
    queue = [];
    for (const id of [...picked]) if (position(id) < 0) picked.delete(id);
    if (previewRevision !== signature()) {
      previews.clear();
      previewRevision = signature();
    }
    observer = new IntersectionObserver((entries) => {
      for (const entry of entries)
        if (entry.isIntersecting) {
          observer!.unobserve(entry.target);
          queue.push(entry.target as SVGSVGElement);
        }
      void load();
    });
    const selected = editor.model.slide.id;
    const hadFocus = list.contains(document.activeElement);
    list.replaceChildren(...editor.model.slides.map((slide, i) => {
      const thumb = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      thumb.setAttribute("aria-hidden", "true");
      thumb.setAttribute("class", "thumb");
      thumb.setAttribute("data-slide", slide.id);
      const button = h("button", {
        type: "button",
        attrs: { "aria-current": slide.id === selected ? "true" : null, title: "Drag to reorder · right-click for more" },
        on: { click: (event: MouseEvent) => {
          if (pick(slide.id, event)) { paintPicks(); editor.templatesChanged?.(); } else void editor.switchTo(slide.id);
        } },
      }, thumb as unknown as Node, label(slide, i), tag(slide));
      if (slide.id === selected) display(thumb, editor.model.scene);
      else if (previews.has(slide.id)) display(thumb, previews.get(slide.id)!);
      else observer!.observe(thumb);
      return h("li", { class: (slide.hidden ? "skipped" : "") + (picked.has(slide.id) ? " picked" : ""), attrs: { draggable: "true", "data-slide": slide.id } }, button);
    }));
    const current = list.querySelector<HTMLButtonElement>('[aria-current="true"]');
    current?.scrollIntoView({ block: "nearest" });
    if (hadFocus) current?.focus({ preventScroll: true });
  }
  return { render, shift, picks };
}
