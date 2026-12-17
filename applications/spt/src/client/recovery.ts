import { confirmDialog, h, labelled, openDialog } from "./kit.js";
import type { Editor, State } from "./types.js";

interface Settings { enabled:boolean; interval:number; retention:number; startup:boolean; restore:boolean; home:boolean }
export interface SaveState {
  portable:number; settings: Settings; generation: string; revision: number; time: number;
  error: string; saving: boolean; destination?: string;
}
interface Snapshot { session:string; revision:number; title:string; saved:number; manual:number; size:number }
export function recovery(editor: Editor, adopt: (model:State,note:string)=>Promise<void>, dirty:()=>boolean, updated:(status:SaveState)=>void, pending:()=>number=()=>0) {
  const status = document.getElementById("saveState")!;
  let state: SaveState, recovered = "", timer = 0, note = "", noteAt = -1;
  /** What the person is told about their work, in plain words. Six states are kept apart so none is mistaken for another:
   *  Pending edits (still on their way to the server), Recovery copy saved (kept by SPT, not a file), File saved (written to the
   *  file that was opened), Download started (a copy was sent to Downloads), Draft recovered, and Save failed. */
  function paint() {
    if (!state || !editor.model) return;
    if (noteAt !== editor.model.revision) note = "";       // a note describes the moment it was made, not later work
    const changed = editor.model.generation !== state.generation || editor.model.revision !== state.revision || dirty();
    const stamp = state.time ? " · "+new Date(state.time*1000).toLocaleTimeString() : "";
    const text = state.error ? "Save failed" : pending()>0 ? "Pending edits" : state.saving ? "Saving…" : !state.settings.enabled ? "Autosave disabled" :
      changed ? "Unsaved changes" : note ? note : recovered === editor.model.generation && !state.time ? "Recovered presentation" :
      !state.time ? "Ready" : state.destination ? "File saved · "+state.destination : "Recovery copy saved";
    status.textContent = text+(text==="Pending edits"||text===note?"":stamp);
    status.title = state.error || (state.destination ? "Authorized file · "+state.destination : "Local recovery only. Download a portable .spt to keep it.");
    status.classList.toggle("error", Boolean(state.error));
  }
  async function update() {
    clearTimeout(timer);
    try { const response=await editor.api.get<SaveState>("/save");if(response.generation!==editor.model.generation)return;state=response;updated(state);paint(); }
    catch { status.textContent = "Save status unavailable"; }
    if (state && !state.error && state.settings.enabled && (state.saving || state.revision !== editor.model.revision))
      timer = window.setTimeout(update,850);
  }
  function changed() {
    paint();
    clearTimeout(timer);
    timer = window.setTimeout(update,700);
  }
  function settings() {
    const pref = state.settings;
    const enabled = h("input",{type:"checkbox",checked:pref.enabled}), startup = h("input",{type:"checkbox",checked:pref.startup});
    const restore=h("input",{type:"checkbox",checked:pref.restore,id:"restoreWorkspace"});
    const homeStart=h("input",{type:"checkbox",checked:pref.home,id:"showHome"});
    const interval = h("select",{}, ...[30,60,300,600,900,1800,3600].map(n=>new Option(n===30?"30 seconds":n/60+" min",String(n))));
    interval.value = String(pref.interval);
    const keep = h("input",{type:"number",value:String(pref.retention),attrs:{min:1,max:20}});
    openDialog({title:"Autosave and recovery",body:[
      labelled("Enable autosave",enabled), labelled("Maximum interval",interval),labelled("Recovery copies per session (1–20)",keep),
      labelled("Offer recovery on startup",startup),labelled("Restore open presentations and views on startup",restore),labelled("Show Home on start",homeStart),h("p",{text:status.title}),
      h("button",{class:"btn",type:"button",text:"Browse recovery copies",on:{click:()=>void browse()}})],
      actions:[{label:"Apply",kind:"primary",run:async()=>{
        state = await editor.api.post<SaveState>("/autosave",{enabled:enabled.checked,interval:Number(interval.value),retention:keep.valueAsNumber,startup:startup.checked,restore:restore.checked,home:homeStart.checked});
        (document.getElementById("homeStartup") as HTMLInputElement).checked=state.settings.home;
        changed(); return true;
      }}]});
  }
  async function browse(automatic=false) {
    const copies = await editor.api.get<Snapshot[]>("/recovery");
    const groups = new Map<string, Snapshot[]>();
    for (const copy of copies) {
      if (!groups.has(copy.session)) groups.set(copy.session,[]);
      groups.get(copy.session)!.push(copy);
    }
    let dialog: ReturnType<typeof openDialog>;
    const body: HTMLElement[] = [];
    for (const [session, group] of groups) {
      const latest = group.find(c=>!c.manual), manual = group.find(c=>c.manual);
      if (automatic && (!latest || (manual && manual.revision>=latest.revision))) continue;
      const item = latest || manual!;
      const picker = h("select",{},new Option("Latest valid recovery copy",""),
        ...group.filter(c=>!c.manual).map(c=>new Option("Revision "+c.revision+" · "+new Date(c.saved*1000).toLocaleString()+" · "+Math.ceil(c.size/1024)+" KB",String(c.revision))));
      const row = h("section",{class:"rbody"}, h("strong",{text:item.title}),h("small",{text:new Date(item.saved*1000).toLocaleString()}));
      const action = (label:string,action:string) => h("button",{type:"button",class:"btn small",text:label,on:{click:async()=>{
        try {
          if (action==="discard") {
            if (!await confirmDialog({title:"Discard copies?",message:"This removes all snapshots from this session.",confirmLabel:"Discard",danger:true})) return;
            await editor.api.post("/recovery",{...editor.version(),session,action});
            row.remove();
          } else {
            await editor.edit();
            const next = await editor.api.post<State>("/recovery",{...editor.version(),session,action,
              snapshot:action==="recover" && picker.value ? Number(picker.value) : null});
            dialog.close();
            recovered = next.generation;
            await adopt(next,"Recovered presentation · save a copy to keep it");
            await update();
          }
        } catch(e) { row.append(h("p",{text:String(e)})); }
      }}});
      if (latest) row.append(picker,action("Recover","recover"));
      if (manual) row.append(action("Open last manual version","manual"));
      row.append(action("Discard","discard"));
      body.push(row);
    }
    if (body.length || !automatic) dialog=openDialog({title:"Presentation recovery",body:body.length?body:[h("p",{text:"No previous sessions."})],
      noCancel:true,actions:[{label:"Close",run:()=>true}]});
  }
  status.onclick = settings;
  return {note:(text:string)=>{note=text;noteAt=editor.model.revision;paint();},changed, paint, settings, browse, update, use:(s:SaveState)=>{state=s;changed();}, start:(initial:SaveState,homeLists=false)=>{
    state=initial;
    paint();
    if (!homeLists&&state.settings.startup&&!state.settings.restore) void browse(true).catch(e=>editor.message(String(e),true));
  }, destination:()=>state?.destination};
}
