/** Ordered document summaries, a single mounted editor and one cached view per session. */
import { createClient, glyph, h, labelled, openDialog, openMenu, promptDialog, queryString, saveBlob } from "./kit.js";
import type { Editor, State } from "./types.js";
import type { SaveState } from "./recovery.js";

export interface View {
  slide?:string; selection?:string[]; zoom?:number; left?:number; top?:number;
  timeline?:boolean; time?:number; timeZoom?:number;
}
export interface Tab {
  generation:string; revision:number; title:string; name:string; save:SaveState;
  dirty:boolean; presenting:boolean; canReveal:boolean; view:View;
}
interface Layout {active:string;tabs:Tab[];recent:string[];warnings:string[];launched?:boolean}
interface Hooks {
  capture():View;
  mount(state:State,view:View):void;
  finish():Promise<boolean>;
  busy():boolean;
  release(id:string):void;
  queue(task:()=>Promise<void>):Promise<void>;
}
export const clientFor=(id:string)=>createClient({slug:"spt",base:"/api/docs/"+encodeURIComponent(id)});
const picker=(window as Window & {showSaveFilePicker?:(options:{suggestedName:string})=>Promise<FileSystemFileHandle>}).showSaveFilePicker;
const digest=async(file:Blob)=>Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",await file.arrayBuffer()))).join(".");
const filename=(s:string)=>s.replace(/[\\/:*?"<>|]+/g,"_").replace(/\.spt$/i,"").trim().slice(0,200)+".spt";
const $=(id:string)=>document.getElementById(id)!;
const version=(t:Tab)=>({generation:t.generation,revision:t.revision});

export function documentTabs(editor:Editor,hooks:Hooks){
  const root=createClient({slug:"spt"}), strip=$("deckStrip"), list=$("deckTabs");
  const cached=new Map<string,State>(), handles=new Map<string,{handle:FileSystemFileHandle;hash:string}>();
  const errors=new Map<string,string>();
  let tabs:Tab[]=[],recent:string[]=[], timer=0,typing=false,drag="", clipboard:State["clipboard"];
  let serial=Promise.resolve(), changes=0, writing=0;
  const current=()=>editor.model?.generation;
  const find=(id:string)=>tabs.find(t=>t.generation===id);
  const selected=()=>find(current());
  const dirty=()=>typing||writing>0||tabs.some(t=>t.dirty);
  function paint(){
    const focus=list.contains(document.activeElement)?(document.activeElement as HTMLElement)?.closest<HTMLElement>("[data-sid]")?.dataset.sid:null;
    const scroll=list.scrollLeft;
    list.replaceChildren(...tabs.map(tab=>{
      const id=tab.generation, active=id===current(), problem=errors.get(id)||tab.save.error;
      const unsaved=tab.dirty||active&&typing;
      const title=tab.name+(unsaved?" · Unsaved changes":"")+(problem?" · Save failed. "+problem:"");
      const button=h("button",{class:"deck-tab",type:"button",title,attrs:{role:"tab","aria-selected":active?"true":"false",
        "aria-label":title,tabindex:active?0:-1}},glyph("file"),h("span",{text:tab.name}),
        h("span",{class:problem?"save-error":"edit-dot",text:problem?"!":unsaved?"●":"",attrs:{"aria-hidden":"true"}}));
      const close=h("button",{class:"deck-close",type:"button",title:"Close "+tab.name,text:"×",attrs:{"aria-label":"Close "+tab.name,tabindex:-1}});
      const item=h("div",{class:"deck-item"+(active?" active":""),attrs:{"data-sid":id,draggable:"true"}},button,close);
      button.onclick=()=>void select(id);
      close.onclick=()=>void closeTabs([id]);
      item.onmousedown=e=>{if(e.button===1)e.preventDefault();};
      item.onauxclick=e=>{if(e.button===1){e.preventDefault();void closeTabs([id]);}};
      item.oncontextmenu=e=>{e.preventDefault();menu(id,button,{x:e.clientX,y:e.clientY});};
      item.ondragstart=e=>{drag=id;e.dataTransfer!.setData("application/x-spt-tab",id);e.dataTransfer!.effectAllowed="move";};
      item.ondragend=()=>{drag="";};
      item.ondragover=e=>{if(drag){e.preventDefault();e.dataTransfer!.dropEffect="move";}};
      item.ondrop=e=>{
        if(!drag||drag===id)return;
        e.preventDefault();e.stopPropagation();
        const from=drag;drag="";
        const order=tabs.map(t=>t.generation),index=order.indexOf(id);
        order.splice(order.indexOf(from),1);order.splice(index,0,from);
        void run(async()=>sync(await root.post<Layout>("/workspace",{generation:current(),order})));
      };
      return item;
    }));
    $("dirty").hidden=!(selected()?.dirty||typing);
    list.scrollLeft=scroll;
    if(focus)list.querySelector<HTMLButtonElement>('[data-sid="'+CSS.escape(focus)+'"] .deck-tab')?.focus({preventScroll:true});
  }
  function sync(layout:Layout){
    tabs=layout.tabs;recent=layout.recent;
    for(const id of cached.keys())if(!find(id)){cached.delete(id);handles.delete(id);errors.delete(id);hooks.release(id);}
    paint();
  }
  function record(state:State){
    const t=find(state.generation);
    if(t)Object.assign(t,state.tab);
    cached.set(state.generation,state);clipboard=state.clipboard;
    changes++;typing=false;paint();schedule();
  }
  function schedule(){
    clearTimeout(timer);
    timer=window.setTimeout(async()=>{
      if(!selected()||writing)return;
      const turn=changes;
      try{
        const result=await root.post<Layout>("/workspace",{generation:current(),view:hooks.capture()});
        if(turn!==changes||writing)return;
        if(result.tabs.map(t=>t.generation).join()===tabs.map(t=>t.generation).join())sync(result);
        if(tabs.some(t=>!t.save.error&&t.save.settings.enabled&&t.save.revision<t.revision))schedule();
      }catch(e){editor.message(String(e),true);}
    },750);
  }
  async function mount(id:string,opened?:State){
    const t=find(id);
    if(!t)throw Error("This presentation is no longer open.");
    const hit=opened||cached.get(id);
    const state=hit&&hit.revision===t.revision?hit:await clientFor(id).get<State>("/document",{slide:t.view.slide});
    if(!opened&&cached.size)state.clipboard=clipboard;
    state.tab=t;
    hooks.mount(state,t.view);
    list.querySelector('[aria-selected="true"]')?.scrollIntoView({block:"nearest",inline:"nearest"});
  }
  /** Finish drafts before a switch. Structural changes and their redraw are serialized with native edits. */
  function run(task:()=>Promise<void>){
    const work=async()=>{
      if(hooks.busy()){editor.message("Finish dragging before switching presentations.",true);return;}
      writing++;
      try{
        const before=hooks.capture();
        if(!await hooks.finish())return;
        await hooks.queue(async()=>{
          if(!selected())return;
          const view={...hooks.capture(),time:before.time,timeline:before.timeline,timeZoom:before.timeZoom};
          sync(await root.post<Layout>("/workspace",{generation:current(),view}));
          await task();
        });
      } finally {writing--;schedule();}
    };
    serial=serial.then(work,work).catch(e=>{editor.message(String(e),true);});
    return serial;
  }
  function select(id:string){
    return run(async()=>{
      if(!find(id))return;
      sync(await root.post<Layout>("/workspace",{generation:current(),active:id}));
      await mount(id);
    });
  }
  function cycle(n:number){
    const i=tabs.findIndex(t=>t.generation===current());
    return select(tabs[(i+n+tabs.length)%tabs.length].generation);
  }
  function create(duplicate=false,source=current()){
    return run(async()=>{
      const t=find(source)!;
      const state=await clientFor(source).post<State>("/new",{...version(t),duplicate});
      await adopt(state,duplicate?"Duplicated presentation":"New presentation");
    });
  }
  async function adopt(next:State,note:string){
    sync(await root.get<Layout>("/workspace"));
    await mount(next.generation,next);
    editor.message(note);
  }
  function open(files:File[]){
    if(!files.length)return;
    return run(async()=>{
      const failures:string[]=[];
      for(const file of files){
        try {
          if(!/\.spt$/i.test(file.name))throw Error("Choose an .spt file.");
          const next=await editor.api.upload<State>("/open"+queryString({...editor.version(),name:file.name}),file);
          await adopt(next,"Opened "+file.name);
        }catch(e){failures.push(file.name+" — "+String(e));}
      }
      if(failures.length)editor.message(failures.join(" · "),true);
    });
  }
  function reopen(){
    return run(async()=>adopt(await root.post<State>("/workspace",{action:"reopen"}),"Reopened presentation"));
  }
  async function write(t:Tab,as=false):Promise<boolean>{
    const sid=t.generation,api=clientFor(sid),guard=version(t);
    let name=t.name,dest=handles.get(sid);
    try{
      if(as){
        const field=h("input",{type:"text",value:t.name,attrs:{maxlength:200}});
        const choice=await openDialog<"download"|"pick">({title:"Save As",body:labelled("Filename",field),
          actions:[{label:"Download",run:()=>"download" as const},...picker?[{label:"Choose file…",kind:"primary" as const,run:()=>"pick" as const}]:[]]}).result;
        if(!choice)return false;
        name=filename(field.value||t.title);
        dest=undefined;
        if(choice==="pick"&&picker){
          const handle=await picker.call(window,{suggestedName:name});
          if(!/\.spt$/i.test(handle.name))throw Error("Choose an .spt destination.");
          for(const [id,d] of handles)if(sid!==id&&await handle.isSameEntry(d.handle))throw Error("Another tab is saving to that file.");
          dest={handle,hash:await digest(await handle.getFile())};name=handle.name;
        }
      }
      const detached=as||!!dest;
      const {blob}=await api.download("/save",undefined,{...guard,detached});
      if(dest){
        if(await digest(await dest.handle.getFile())!==dest.hash)throw Error("File changed on disk. Use Save As to keep both versions.");
        const stream=await dest.handle.createWritable();
        try{await stream.write(blob);await stream.close();}catch(e){await stream.abort().catch(()=>{});throw e;}
        dest.hash=await digest(blob);handles.set(sid,dest);
      }else if(detached||!t.save.destination){
        saveBlob(blob,filename(name));handles.delete(sid);
      }
      const updated=await api.post<Tab>("/saved",{...guard,name,detached});
      Object.assign(t,updated);errors.delete(sid);
      const state=cached.get(sid);if(state)state.tab=updated;
      editor.message((dest||t.save.destination?"File saved · ":"Download started · ")+name);
      return true;
    } catch(e){
      if((e as Error).name!=="AbortError"){
        errors.set(sid,String(e));editor.message(t.name+" · "+String(e),true);
      }
      return false;
    }finally{paint();}
  }
  function save(as=false,id=current()){
    return run(async()=>{const t=find(id);if(t)await write(t,as);});
  }
  async function saveMany(items:Tab[]){
    let failed=0;
    for(const t of items)if(!await write(t))failed++;
    if(failed)editor.message(failed+" presentation(s) could not be saved. All tabs remain open.",true);
    else editor.message(items.length+" presentation(s) saved or sent to Downloads.");
    return !failed;
  }
  function saveAll(){return run(async()=>{await saveMany(tabs.filter(t=>t.dirty||errors.has(t.generation)));});}
  function closeTabs(ids:string[]){
    if(!ids.length)return;
    return run(async()=>{
      const targets=tabs.filter(t=>ids.includes(t.generation));
      if(!targets.length)return;
      if(targets.some(t=>t.presenting))throw Error("End the running slide show before closing its presentation.");
      const changed=targets.filter(t=>t.dirty||errors.has(t.generation));
      let discard=false;
      if(changed.length){
        const answer=await openDialog<"save"|"discard">({title:"Save changes before closing?",body:[
          h("ul",{},...changed.map(t=>h("li",{text:t.name}))),h("p",{text:"Discard removes unsaved recovery copies for these tabs."})],
          actions:[{label:"Discard changes",kind:"danger",run:()=>"discard"},{label:"Save and close",kind:"primary",run:()=>"save"}]}).result;
        if(!answer)return;
        discard=answer==="discard";
        if(!discard&&!await saveMany(changed))return;
      }
      const result=await root.post<Layout>("/workspace",{action:"close",tabs:targets.map(version),discard});
      sync(result);await mount(result.active);
    });
  }
  function menu(id:string,button:HTMLElement,at?:{x:number;y:number}){
    const t=find(id)!;
    const ids=tabs.map(t=>t.generation),index=ids.indexOf(id);
    openMenu(button,[
      {label:"Save",icon:"save",run:()=>void save(false,id)},
      {label:"Save As…",run:()=>void save(true,id)},
      {label:"Rename",run:()=>void run(async()=>{
        const tab=find(id)!;
        const title=await promptDialog({title:"Rename presentation",label:"Presentation title",value:tab.title,maxLength:512,confirmLabel:"Rename"});
        if(!title?.trim())return;
        const state=await clientFor(id).post<State>("/edit",{...version(tab),slide:tab.view.slide,
          operations:[{op:"rename_presentation",title:title.trim()}]});
        Object.assign(tab,state.tab);cached.set(id,state);
        if(id===current())editor.render(state);else paint();
      })},
      {label:"Duplicate presentation",icon:"copy",run:()=>void create(true,id)},
      ...t.canReveal?[{label:"Show in folder",run:()=>void run(async()=>{
        await clientFor(id).post("/reveal",version(find(id)!));
      })}]:[],
      "separator",
      {label:"End slide show",run:()=>void run(async()=>{
        const api=clientFor(id);
        const frame=await api.get<{idle?:boolean;show_id:string;sequence:number}>("/show/frame");
        if(frame.idle){editor.message("No slide show is running for this presentation.");return;}
        await api.post("/show/control",{show_id:frame.show_id,sequence:frame.sequence,action:"stop"});
        sync(await root.get<Layout>("/workspace"));
        editor.message("Slide show ended");
      })},
      {label:"Close",run:()=>void closeTabs([id])},
      {label:"Close other tabs",disabled:ids.length===1,run:()=>void closeTabs(ids.filter(v=>v!==id))},
      {label:"Close tabs to the right",disabled:index===ids.length-1,run:()=>void closeTabs(ids.slice(index+1))},
      {label:"Close all tabs",run:()=>void closeTabs(ids)},
      {label:"Reopen last closed",disabled:!recent.length,run:()=>void reopen()},
    ],{label:t.name,...(at?{at}:{})});
  }
  $("newDeck").onclick=()=>void create();
  list.onwheel=e=>{if(list.scrollWidth>list.clientWidth&&e.deltaY){e.preventDefault();list.scrollLeft+=e.deltaY;}};
  list.onkeydown=e=>{
    const id=(e.target as Element).closest<HTMLElement>("[data-sid]")?.dataset.sid;
    if(!id)return;
    const keys:Record<string,()=>unknown>={
      ArrowLeft:()=>cycle(-1),ArrowRight:()=>cycle(1),Home:()=>select(tabs[0].generation),
      End:()=>select(tabs.at(-1)!.generation),Delete:()=>closeTabs([id]),
      ContextMenu:()=>menu(id,e.target as HTMLElement),
    };
    const task=keys[e.key];if(!task)return;
    e.preventDefault();e.stopPropagation();
    void Promise.resolve(task()).then(()=>list.querySelector<HTMLButtonElement>('[aria-selected="true"]')?.focus());
  };
  strip.ondragover=e=>{if(e.dataTransfer?.types.includes("Files")){e.preventDefault();strip.classList.add("drop-ready");}};
  strip.ondragleave=()=>strip.classList.remove("drop-ready");
  strip.ondrop=e=>{
    strip.classList.remove("drop-ready");
    if(!e.dataTransfer?.files.length)return;
    e.preventDefault();void open(Array.from(e.dataTransfer.files));
  };
  window.addEventListener("keydown",e=>{
    if(!editor.model||!(e.ctrlKey||e.metaKey)||(e.target as Element).closest("dialog,.menu"))return;
    const k=e.key.toLowerCase();
    if(k==="tab"||k==="pageup"||k==="pagedown")void cycle(e.shiftKey||k==="pageup"?-1:1);
    else if(k==="t"&&e.shiftKey)void reopen();
    else if(k==="w")void closeTabs([current()]);
    else if(k==="o")$("fileOpen").click();
    else if(k==="n")void create();
    else return;
    e.preventDefault();e.stopImmediatePropagation();
  },true);
  document.querySelector(".canvas-wrap")!.addEventListener("scroll",schedule);
  for(const id of ["zoom","zoomFit","timeValue","timeZoom","timeScrub"])$(id)?.addEventListener("input",schedule);
  window.addEventListener("pagehide",()=>{
    if(!selected())return;
    void fetch("/api/workspace",{method:"POST",keepalive:true,headers:{"X-SLAI-Spt":"1","Content-Type":"application/json"},
      body:JSON.stringify({generation:current(),view:hooks.capture()})}).catch(()=>{});
  });
  let launched=false;
  async function start(){
    const layout=await root.get<Layout>("/workspace");
    launched=Boolean(layout.launched);
    sync(layout);await mount(layout.active);
    return layout.warnings.join(" ");
  }
  return {start,record,save,saveAll,dirty,create,open,reopen,adopt,schedule,select,launched:()=>launched,active:selected,
    typing(value:boolean){if(value!==typing){typing=value;paint();}},
    update(status:SaveState){
      const t=find(status.generation);
      if(t&&status.revision<=t.revision){t.save=status;t.dirty=status.portable!==t.revision;paint();}
    }};
}
