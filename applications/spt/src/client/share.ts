/** Sharing a deck, after SLAI Writer's Export: choose a format, a name and where it goes, and print.
 *  PDF and picture copies are drawn here with the editor's own scene code, so they match the screen. */
import { h, labelled, openDialog, replace, saveBlob, toast } from "./kit.js";
import { draw, setAssetSource, SLIDE_CSS, type Scene } from "./scene.js";
import type { Editor } from "./types.js";

export interface ShareFormat { id: string; label: string; ending: string; pictures: boolean; lossy: string[]; reason: string | null }
type SaveHandle = { name: string; createWritable(): Promise<{ write(data: Blob): Promise<void>; close(): Promise<void> }> };
type SavePicker = (options: { suggestedName: string }) => Promise<SaveHandle>;

const WIDTH = 1920;   // pixels across a slide picture

const dataURL = (blob: Blob): Promise<string> => new Promise((resolve, reject) => {
  const reader = new FileReader();
  reader.onload = () => resolve(String(reader.result));
  reader.onerror = () => reject(reader.error ?? Error("A picture could not be read."));
  reader.readAsDataURL(blob);
});

/** One slide as a PNG or JPEG. The drawing is turned into a stand-alone SVG, so its pictures travel inside it. */
async function picture(generation:string,scene: Scene, type: string, assets: Map<string, string>): Promise<Blob> {
  for (const command of scene.commands) {
    const id = ["image", "sdrw"].includes(command.kind) ? (command.payload.asset_id as string) : "";
    if (id && !assets.has(id)) {
      const response = await fetch("/api/docs/"+encodeURIComponent(generation)+"/images/" + id, { credentials: "same-origin" });
      if (!response.ok) throw Error("A picture on a slide could not be read.");
      assets.set(id, await dataURL(await response.blob()));
    }
  }
  const { width, height } = scene.canvas;
  const scale = Math.min(WIDTH / width, 4096 / height);
  const px = Math.round(width * scale), py = Math.round(height * scale);
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("width", String(px));
  svg.setAttribute("height", String(py));
  const css = document.createElementNS("http://www.w3.org/2000/svg", "style");
  css.textContent = SLIDE_CSS;
  const prior=setAssetSource((id) => assets.get(id) ?? "");
  try {
    svg.append(css, draw(scene));
  } finally {
    setAssetSource(prior);
  }
  const image = new Image();
  image.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(new XMLSerializer().serializeToString(svg));
  await image.decode();
  const canvas = Object.assign(document.createElement("canvas"), { width: px, height: py });
  canvas.getContext("2d")!.drawImage(image, 0, 0, px, py);
  return new Promise((resolve, reject) => canvas.toBlob((blob) => (blob ? resolve(blob) : reject(Error("A slide could not be drawn."))), type, 0.92));
}

export function sharing(editor: Editor, review: () => void) {
  let formats: ShareFormat[] = [];

  const capture=()=>({api:editor.api,version:editor.version(),slides:editor.model.slides});
  type Source=ReturnType<typeof capture>;
  async function scenes(source:Source,hidden: boolean): Promise<Scene[]> {
    const wanted = source.slides.filter((s) => hidden || !s.hidden);
    if (!wanted.length) throw Error("Every slide is hidden. Tick “Include hidden slides”.");
    const out: Scene[] = [];
    for (const slide of wanted) out.push(await source.api.get<Scene>("/previews/" + slide.id, source.version));
    return out;
  }

  /** The file for one format, drawn first where the format needs pictures. */
  async function build(source:Source,format: ShareFormat, options: Record<string, unknown>, progress: (text: string) => void): Promise<{ blob: Blob; filename: string }> {
    const pictures: Blob[] = [];
    if (format.pictures) {
      const all = await scenes(source,Boolean(options["hidden"])), assets = new Map<string, string>();
      for (const [i, scene] of all.entries()) {
        progress(`Drawing slide ${i + 1} of ${all.length}…`);
        pictures.push(await picture(source.version.generation,scene, format.id === "pdf" ? "image/jpeg" : "image/png", assets));
      }
    }
    progress("Making the copy…");
    const head = JSON.stringify({ options, sizes: pictures.map((p) => p.size) }) + "\n";
    return source.api.download("/share", { ...source.version, format: format.id }, new Blob([head, ...pictures], { type: "application/octet-stream" }));
  }

  async function open(): Promise<void> {
    const origin=editor.model.generation;
    await editor.edit();
    if(origin!==editor.model.generation)return;
    const source=capture();
    const picker = (window as unknown as { showSaveFilePicker?: SavePicker }).showSaveFilePicker;
    const kind = h("select", {}, ...formats.map((f) => new Option(f.reason ? `${f.label} (unavailable)` : f.label, f.id)));
    const name = h("input", { type: "text", value: editor.model.title.replace(/[\\/:*?"<>|]+/g, " ").trim(), attrs: { maxlength: 96 } });
    const password = h("input", { type: "password", attrs: { maxlength: 127, autocomplete: "new-password" } });
    const notes = h("input", { type: "checkbox" });
    const hidden = h("input", { type: "checkbox" });
    const where = h("select", {}, new Option("Download in this browser", "download"), ...(picker ? [new Option("Choose where to save it…", "choose")] : []));
    const passwordRow = labelled("Password to open the PDF (optional)", password, { hint: "Leave empty for no password. It cannot be recovered." });
    const notesRow = h("label", { class: "switch" }, notes, h("span", { text: "Include speaker notes" }));
    const hiddenRow = h("label", { class: "switch" }, hidden, h("span", { text: "Include hidden slides" }));
    const info = h("div", { class: "share-info", attrs: { "aria-live": "polite" } });
    const result = h("div", { class: "share-result", attrs: { role: "status" } });
    const chosen = () => formats.find((f) => f.id === kind.value)!;
    const refresh = (): void => {
      const format = chosen();
      passwordRow.hidden = format.id !== "pdf";
      notesRow.hidden = !["pptx", "md"].includes(format.id);
      notes.checked = format.id === "pptx";
      hiddenRow.hidden = !format.pictures;
      replace(info, format.reason ? h("p", { class: "assist-error", text: format.reason }) : null,
        format.lossy.length ? h("p", { class: "muted", text: "Not kept in this format: " + format.lossy.join("; ") + "." }) : null);
      replace(result);
    };
    kind.addEventListener("change", refresh);
    refresh();

    openDialog<true>({
      title: "Share", cancelLabel: "Close",
      body: [labelled("Format", kind), labelled("File name", name), passwordRow, notesRow, hiddenRow, labelled("Deliver", where), info, result],
      actions: [
        { label: "Print…", run: async () => { await print(); return undefined; } },
        { label: "Review deck", run: () => { queueMicrotask(review); return true as const; } },
        {
          label: "Create copy", kind: "primary", run: async () => {
            const format = chosen();
            if (format.reason) throw Error(format.reason);
            // The save window has to open straight from the click, before the copy is made.
            let handle: SaveHandle | null = null;
            if (where.value === "choose" && picker) {
              const ending = format.id === "png" && source.slides.length > 1 ? ".zip" : format.ending;
              try {
                handle = await picker({ suggestedName: (name.value.trim() || "Presentation") + ending });
              } catch (e) {
                if ((e as Error).name === "AbortError") return undefined;
                throw e;
              }
            }
            const options = { name: name.value.trim(), password: password.value, notes: notes.checked, hidden: hidden.checked };
            const { blob, filename } = await build(source,format, options, (text) => replace(result, h("p", { text })));
            if (handle) {
              const stream = await handle.createWritable();
              await stream.write(blob);
              await stream.close();
            } else saveBlob(blob, filename);
            const made = new File([blob], handle?.name ?? filename, { type: blob.type });
            // Windows' own share window (e-mail, Teams, nearby devices), where the browser can hand it this kind of file.
            const canSend = typeof navigator.canShare === "function" && navigator.canShare({ files: [made] });
            replace(result,
              h("p", { text: `${handle ? "Saved" : "Downloaded"} ${made.name} (${Math.max(1, Math.round(blob.size / 1024))} KB).` }),
              canSend ? h("button", {
                class: "btn", type: "button", text: "Send with Windows share…",
                on: { click: () => void navigator.share({ files: [made] }).catch((e: Error) => { if (e.name !== "AbortError") toast("Windows could not share this file.", { kind: "error" }); }) },
              }) : null);
            return undefined;
          },
        },
      ],
    });
  }

  /** Print the visible slides, one to a page, drawn as vectors. The browser's print window can also save a PDF. */
  async function print(): Promise<void> {
    const origin=editor.model.generation;
    await editor.edit();
    if(origin!==editor.model.generation)return;
    await editor.enqueue(async () => {
      const all = await scenes(capture(),false);
      const { width, height } = all[0]!.canvas;
      const root = h("div", { id: "printRoot", attrs: { "aria-hidden": "true" } }, ...all.map((scene) => {
        const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
        svg.setAttribute("viewBox", `0 0 ${scene.canvas.width} ${scene.canvas.height}`);
        svg.append(draw(scene));
        return svg;
      }));
      document.getElementById("printRoot")?.remove();
      document.body.append(root);
      // The paper takes the slide's shape. Rules are added through the stylesheet, as the page allows no inline styles.
      const sheet = [...document.styleSheets].find((s) => s.href?.endsWith("/styles.css"))!;
      const at = sheet.insertRule(`@page { size: ${width}pt ${height}pt; margin: 0; }`, sheet.cssRules.length);
      const done = (): void => {
        window.removeEventListener("afterprint", done);
        sheet.deleteRule(at);
        root.remove();
      };
      window.addEventListener("afterprint", done);
      await Promise.all([...root.querySelectorAll("image")].map((i) => new Promise<void>((resolve) => {
        const probe = new Image();
        probe.onload = probe.onerror = () => resolve();
        probe.src = i.getAttribute("href")!;
      })));
      window.print();
    });
  }

  return { setUp: (list: ShareFormat[]) => { formats = list; }, open, print };
}
