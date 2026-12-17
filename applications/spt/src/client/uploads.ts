/** Local reusable assets. Only immutable content IDs cross the drag boundary. */
import { ApiError, confirmDialog, h, openDialog, promptDialog, queryString } from "./kit.js";
import { localPoint } from "./mode.js";
import type { Editor, State } from "./types.js";

export const accept = ".png,.jpg,.jpeg,.gif,.webp,.bmp,.svg,.sdrw";
const type = "application/x-spt-upload";
interface Entry {
  id: string; name: string; original: string; created: number; used: number; alt: string;
  width: number; height: number; media_type: string; size: number; unit?: string; bounds?: number[];
}
const $ = <T extends HTMLElement = HTMLInputElement>(id: string) => document.getElementById(id) as T;
const message = (e: unknown) => e instanceof ApiError ? e.friendly : String(e);
export function uploads(editor: Editor, settle: () => void) {
  const panel = $("uploadsPanel"), list = $("assetList"), info = $("assetInfo"), file = $("assetFiles");
  const search = $("assetSearch"), filter = $("assetType"), sort = $("assetSort");
  let all: Entry[] = [], limit = 48;
  const kind = (a: Entry) => a.unit ? "drawing" : "image";
  const image = (a: Entry) => h("img", { attrs: { loading: "lazy", src: editor.asset("/uploads/"+a.id), alt: a.alt, draggable: "false" } });
  const button = (text: string, fn: () => void) => h("button", {type:"button", class:"btn small ghost", text, on:{click:fn}});
  const report = (error: unknown) => { info.textContent = message(error); editor.message(message(error), true); };
  async function manage(a: Entry, action: string) {
    let name = a.name;
    if (action === "rename") {
      const value = await promptDialog({title:"Rename upload",label:"Name",value:name,maxLength:255,confirmLabel:"Rename"});
      if (!value) return;
      name = value;
    } else if (!await confirmDialog({title:"Remove upload?",message:"Existing presentations keep their embedded copy.",confirmLabel:"Remove",danger:true})) return;
    await editor.api.post("/uploads/manage", {action,id:a.id,name});
    await refresh();
  }
  function show() {
    const found = all.filter(a => a.name.toLocaleLowerCase().includes(search.value.trim().toLocaleLowerCase()) &&
      (!filter.value || filter.value === kind(a))).sort((a,b) => sort.value === "name" ? a.name.localeCompare(b.name) :
      sort.value === "type" ? a.media_type.localeCompare(b.media_type) : sort.value === "used" ? b.used-a.used : b.created-a.created);
    list.replaceChildren();
    info.textContent = found.length ? found.length+" available" : all.length ? "No matching uploads" : "Drop images or SDRW drawings here to reuse them.";
    for (const a of found.slice(0, limit)) {
      const bounds = a.bounds, dims = bounds ? [bounds[2]-bounds[0],bounds[3]-bounds[1]] : [a.width,a.height];
      const details = dims.map(n => Number(n.toFixed(2))).join(" × ")+" "+(a.unit || "px")+" · "+Math.ceil(a.size/1024)+" KB";
      const add = h("button", {class:"asset-thumb",type:"button",title:"Insert "+a.name,attrs:{draggable:"true"}},image(a),h("span",{text:a.name}));
      add.ondragstart = e => { e.dataTransfer!.setData(type, a.id); e.dataTransfer!.effectAllowed = "copy"; };
      add.onclick = () => void importFiles([], true, undefined, [a.id]);
      const preview = button("Preview", () => openDialog({title:a.name,body:[h("div",{class:"asset-preview"},image(a)),
        h("p",{text:a.original+" · "+details+" · "+new Date(a.created*1000).toLocaleString()})],noCancel:true,
        actions:[{label:"Close",run:()=>true}]}));
      list.append(h("article",{}, add, h("small",{text:details}), h("div",{class:"asset-actions"},preview,
        button("Rename",()=>void manage(a,"rename").catch(report)),button("Remove",()=>void manage(a,"remove").catch(report)))));
    }
    if (found.length>limit) list.append(button("Show more",()=>{limit+=48;show();}));
  }
  async function refresh() {
    info.textContent = "Loading uploads…";
    all = await editor.api.get<Entry[]>("/uploads");
    show();
  }
  async function importFiles(files: File[], insert: boolean, at?: {x:number;y:number}, ids: string[] = []) {
    if (files.length > 32) return report("Choose up to 32 files at once.");
    const errors: string[] = [], slide = editor.model.slide.id, generation = editor.model.generation;
    settle();
    void editor.edit();
    await editor.enqueue(async () => {
      for (const f of files) {
        try {
          if (f.size > 32*1024*1024) throw Error("File exceeds 32 MiB.");
          info.textContent = "Importing "+f.name;
          ids.push((await editor.api.upload<{id:string}>("/uploads"+queryString({name:f.name}),f)).id);
        } catch(e) { errors.push(f.name+" — "+message(e)); }
      }
      if (insert && ids.length && generation === editor.model.generation && slide === editor.model.slide.id) {
        const next = await editor.api.post<State>("/uploads/insert", {...editor.version(),slide,ids,...at});
        editor.select(next.selected_objects!);
        editor.render(next);
      }
      if (!panel.hidden) await refresh();
      if (errors.length) report(errors.join(" · "));
      else editor.message(ids.length+" file(s) "+(insert?"inserted":"uploaded"));
    });
  }
  $("uploads").onclick = () => {
    panel.hidden = !panel.hidden;
    $("slidesPanel").hidden = !panel.hidden;
    $("uploads").setAttribute("aria-expanded",String(!panel.hidden));
    if (!panel.hidden) void refresh().catch(report);
  };
  $("uploadsClose").onclick = () => $("uploads").click();
  $("assetPick").onclick = () => file.click();
  file.onchange = () => { const files = Array.from(file.files || []); file.value = ""; if (files.length) void importFiles(files,false); };
  search.oninput = filter.onchange = sort.onchange = () => { limit = 48; show(); };
  $("assetView").onclick = () => { $("assetView").textContent = list.classList.toggle("as-list") ? "Grid view" : "List view"; };
  for (const zone of [editor.surface, panel] as Element[]) {
    const insert = zone === editor.surface;
    const relevant = (d: DataTransfer) => d.types.includes("Files") || (insert && d.types.includes(type));
    zone.addEventListener("dragover", ev => {
      const e = ev as DragEvent;
      if (!e.dataTransfer || !relevant(e.dataTransfer)) return;
      e.preventDefault();
      e.dataTransfer.dropEffect = "copy";
      zone.classList.add("drop-ready");
      if(insert)editor.snapping.point(localPoint(editor.surface,e),e.altKey);
    });
    zone.addEventListener("dragleave", ev => {
      if (!zone.contains((ev as DragEvent).relatedTarget as Node)) zone.classList.remove("drop-ready");
    });
    zone.addEventListener("drop", ev => {
      const e = ev as DragEvent, d = e.dataTransfer;
      zone.classList.remove("drop-ready");
      if (!d || !relevant(d)) return;
      e.preventDefault();
      const id = d.getData(type);
      void importFiles(Array.from(d.files),insert,insert?editor.snapping.point(localPoint(editor.surface,e),e.altKey):undefined,id?[id]:[]);
      editor.snapping.clear();
    });
  }
  return {refresh:()=>{if(!panel.hidden) void refresh().catch(report);}};
}
