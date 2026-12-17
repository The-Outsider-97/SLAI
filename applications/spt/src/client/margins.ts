/** Margin lines, as in SLAI Writer: dashed lines on the slide that can be dragged, with the distance shown beside them.
 *  They are kept in the presentation, apply to every slide, and never appear in a show or an export. */
import { s, h, labelled, openDialog, confirmDialog, openMenu } from "./kit.js";
import { localPoint, pixel } from "./mode.js";
import { REACH, visibleGuides, type Axis, type Guide, type Margins } from "./snap.js";
import type { Editor } from "./types.js";

type Side = "top" | "right" | "bottom" | "left";
const NAMES: Record<Side, string> = { top: "Top margin", right: "Right margin", bottom: "Bottom margin", left: "Left margin" };
const SIDES = Object.keys(NAMES) as Side[];
const upright = (side: Side) => side === "left" || side === "right";
const OPPOSITE: Record<Side, Side> = { top: "bottom", bottom: "top", left: "right", right: "left" };

export function marginLines(editor: Editor) {
  const surface = editor.surface;
  const $ = (id: string) => document.getElementById(id) as HTMLInputElement;
  let drag: { pointer: number; side: Side; value: number } | null = null;

  const current = (): Margins | null => editor.model.margins;
  const size = (side: Side) => editor.model.scene.canvas[upright(side) ? "width" : "height"];
  /** Where the line of a margin of `value` points is drawn. */
  const at = (side: Side, value: number) => (side === "left" || side === "top" ? value : size(side) - value);

  function save(next: Margins): Promise<void> {
    return editor.edit([{ op: "set_margins", margins: next }]);
  }

  /** Draw the lines. Called after every redraw of the slide. */
  function paint(): void {
    surface.querySelector(":scope > .margin-layer")?.remove();
    const margins = current();
    paintCustom();
    if (!margins?.visible) return;
    const { width, height } = editor.model.scene.canvas;
    const layer = s("g", { class: "margin-layer" }, ...SIDES.map((side) => {
      const p = at(side, drag?.side === side ? drag.value : margins[side]);
      return s("line", { class: "margin-line", attrs: { "data-margin": side, ...(upright(side) ? { x1: p, x2: p, y1: 0, y2: height } : { x1: 0, x2: width, y1: p, y2: p }) } });
    }));
    surface.append(layer);
  }

  function readout(side: Side, value: number, e: PointerEvent, name=NAMES[side]): void {
    surface.querySelector(":scope > .margin-readout")?.remove();
    const unit = pixel(surface), p = localPoint(surface, e), { width, height } = editor.model.scene.canvas;
    const label = `${name} ${Number(value.toFixed(1))} pt`, wide = (label.length * 6.6 + 14) * unit, tall = 20 * unit;
    const x = Math.min(width - wide, Math.max(0, upright(side) ? at(side, value) + 6 * unit : p.x + 12 * unit));
    const y = Math.min(height - tall, Math.max(0, upright(side) ? p.y - tall : at(side, value) + 6 * unit));
    surface.append(s("g", { class: "margin-readout" },
      s("rect", { attrs: { x, y, width: wide, height: tall, rx: 6 * unit } }),
      s("text", { text: label, attrs: { x: x + wide / 2, y: y + tall / 2, "font-size": 11 * unit } })));
  }
  const clearReadout = () => surface.querySelector(":scope > .margin-readout")?.remove();

  /** The line under the pointer, if any; objects and handles come before lines. */
  function near(e: PointerEvent): Side | null {
    const margins = current();
    if (!margins?.visible || (e.target as Element).closest("[data-object], [data-handle]")) return null;
    const p = localPoint(surface, e), reach = REACH * pixel(surface);
    let best: Side | null = null, closest = reach;
    for (const side of SIDES) {
      const d = Math.abs((upright(side) ? p.x : p.y) - at(side, margins[side]));
      if (d <= closest) [best, closest] = [side, d];
    }
    return best;
  }

  /** Start dragging the line under the pointer. False if there is none. */
  function grab(e: PointerEvent): boolean {
    if(grabCustom(e))return true;
    picked.clear();paintCustom();
    const side = near(e), margins = current();
    if (!side || !margins) return false;
    e.preventDefault();
    drag = { pointer: e.pointerId, side, value: margins[side] };
    surface.setPointerCapture(e.pointerId);
    readout(side, drag.value, e);
    return true;
  }
  surface.addEventListener("pointermove", (e) => {
    if(moveCustom(e))return;
    if (!drag) {
      const side = e.buttons ? null : near(e);
      surface.style.cursor = side ? (upright(side) ? "col-resize" : "row-resize") : "";
      const margins = current();
      if (side && margins) readout(side, margins[side], e);
      else clearReadout();
      return;
    }
    if (drag.pointer !== e.pointerId) return;
    const p = localPoint(surface, e), margins = current()!;
    const axis=upright(drag.side)?"x":"y";
    const place = editor.snapping.point(p,e.altKey,[],axis,["margin-"+drag.side])[axis];
    const raw = drag.side === "left" || drag.side === "top" ? place : size(drag.side) - place;
    // A line may not cross the one opposite.
    drag.value = Math.min(size(drag.side) - margins[OPPOSITE[drag.side]] - 8, Math.max(0, Number(raw.toFixed(3))));
    paint();
    readout(drag.side, drag.value, e);
  });
  surface.addEventListener("pointerup", (e) => {
    if(endCustom(e))return;
    if (!drag || drag.pointer !== e.pointerId) return;
    const { side, value } = drag, margins = current()!;
    drag = null;
    clearReadout();
    if (value !== margins[side]) void save({ ...margins, [side]: value });
  });
  surface.addEventListener("pointercancel", () => { drag = null; moving=undefined; clearReadout(); paint(); });
  surface.addEventListener("pointerleave", () => { if (!drag) clearReadout(); });

  /** Show the stored values in the ribbon. */
  function render(): void {
    const key=editor.model.generation+"/"+editor.model.slide.id;
    if(key!==identity){picked.clear();moving=undefined;drag=null;identity=key;}
    const valid=new Set(visibleGuides(editor).map(g=>g.id));
    for(const id of picked)if(!valid.has(id))picked.delete(id);
    paintCustom();
    const margins = current();
    $("marginsOn").checked = Boolean(margins?.visible);
    for (const side of SIDES) {
      const field = $("margin-" + side);
      field.disabled = !margins?.visible;
      if (document.activeElement !== field) field.value = margins ? String(Number(margins[side].toFixed(1))) : "";
    }
  }
  function setUp(): void {
    // One Guides menu holds every guide command, so the group is a single row: [Guides ▾] [scope] [Show] [Lock].
    $("guidesMenu").onclick=()=>openMenu($("guidesMenu"),[
      {label:"Add horizontal guide",icon:"plus",disabled:locked(),run:()=>add("y")},
      {label:"Add vertical guide",icon:"plus",disabled:locked(),run:()=>add("x")},
      "separator",
      {label:"Manage guides…",icon:"list",run:manage},
      "separator",
      {label:"Delete selected guide",icon:"trash",disabled:locked()||!all().some(g=>picked.has(g.id)&&!g.locked),run:()=>void remove(false)},
      {label:"Clear guides…",icon:"trash",danger:true,disabled:locked()||!all().some(g=>!g.locked),run:()=>void remove(true)},
    ],{label:"Guides"});
    $("showGuides").onchange=$("lockGuides").onchange=()=>{picked.clear();paintCustom();};
    $("marginsOn").onchange = () => {
      const { width, height } = editor.model.scene.canvas, usual = Math.round(Math.min(width, height) / 15);
      const kept = current() ?? { top: usual, right: usual, bottom: usual, left: usual, visible: false };
      void save({ ...kept, visible: $("marginsOn").checked });
    };
    for (const side of SIDES) {
      const field = $("margin-" + side);
      field.onchange = () => {
        const margins = current(), value = field.valueAsNumber;
        if (!margins) return;
        if (!(value >= 0 && value < size(side) - margins[OPPOSITE[side]])) {
          field.value = String(margins[side]);
          return editor.message(`${NAMES[side]}: enter 0 or more, and leave room on the slide.`, true);
        }
        void save({ ...margins, [side]: value });
      };
    }
  }


  const picked=new Set<string>();
  let identity="";
  let moving:{pointer:number;start:{x:number;y:number};main:Guide;delta:{x:number;y:number}}|undefined;
  const extent=(axis:Axis)=>editor.model.scene.canvas[axis==="x"?"width":"height"];
  const label=(axis:Axis)=>axis==="x"?"Vertical":"Horizontal";
  const coord=(v:number)=>Number(v.toFixed(3));
  const locked=()=>$("lockGuides").checked;
  const all=()=>editor.model.guides;
  const submit=(guides:Guide[])=>editor.edit([{op:"set_guides",guides}]);
  function add(axis:Axis,at?:number) {
    if(locked())return editor.message("Unlock guides to add a line.",true);
    let position=coord(Math.min(extent(axis),Math.max(0,at??extent(axis)/2)));
    if(at===undefined){
      const used=new Set(visibleGuides(editor).filter(g=>g.axis===axis).map(g=>g.position));
      for(let i=0;used.has(position)&&i<used.size;i++)position=coord((position+16)%extent(axis));
    }
    const id=crypto.randomUUID();
    const g={id,axis,position,scope:$("guideScope").value==="deck"?"deck":editor.model.slide.id,
      name:label(axis)+" "+(all().length+1),color:axis==="x"?"#008eae":"#9761d6",visible:true,locked:false,snap:true};
    $("showGuides").checked=true;
    picked.clear();picked.add(id);
    void submit([...all(),g]);
  }
  async function remove(clear:boolean){
    if(locked())return;
    if(clear&&!await confirmDialog({title:"Clear custom guides?",message:"Remove unlocked guides on all slides? The four primary margins stay in place.",confirmLabel:"Clear guides",danger:true}))return;
    const kept=all().filter(g=>g.locked||!clear&&!picked.has(g.id));
    if(kept.length!==all().length)await submit(kept);
  }
  function paintCustom(){
    surface.querySelector(":scope > .custom-guides")?.remove();
    if(!$("showGuides").checked)return;
    const layer=s("g",{class:"custom-guides","attrs":{"aria-hidden":"true"}});
    for(const g of visibleGuides(editor)){
      if(!g.visible)continue;
      const chosen=picked.has(g.id), pos=g.position+(chosen&&!g.locked&&moving?moving.delta[g.axis]:0);
      layer.append(s("line",{class:"custom-guide"+(chosen?" selected":"")+(g.locked||locked()?" fixed":""),
        attrs:{"data-guide":g.id,stroke:g.color,...(g.axis==="x"?{x1:pos,x2:pos,y1:0,y2:extent("y")}:{y1:pos,y2:pos,x1:0,x2:extent("x")})}}));
    }
    surface.append(layer);
  }
  function nearCustom(e:PointerEvent){
    if(locked()||!$("showGuides").checked||(e.target as Element).closest("[data-object],[data-handle]"))return;
    const point=localPoint(surface,e);
    let best:Guide|undefined,d=REACH*pixel(surface);
    for(const g of visibleGuides(editor)){
      const gap=Math.abs(point[g.axis]-g.position);
      if(g.visible&&!g.locked&&gap<=d){d=gap;best=g;}
    }
    return best;
  }
  function grabCustom(e:PointerEvent){
    const main=nearCustom(e);
    if(!main)return false;
    e.preventDefault();
    if(e.shiftKey&&picked.delete(main.id)){paintCustom();return true;}
    if(!e.shiftKey&&!picked.has(main.id))picked.clear();
    picked.add(main.id);
    moving={pointer:e.pointerId,start:localPoint(surface,e),main,delta:{x:0,y:0}};
    surface.setPointerCapture(e.pointerId);
    paintCustom();
    return true;
  }
  function moveCustom(e:PointerEvent){
    if(!moving){
      const g=!drag&&!e.buttons&&nearCustom(e);
      if(!g)return false;
      surface.style.cursor=g.axis==="x"?"col-resize":"row-resize";
      readout(g.axis==="x"?"left":"top",g.position,e,g.name);
      return true;
    }
    if(moving.pointer!==e.pointerId)return false;
    const {main,start,delta}=moving,p=localPoint(surface,e);
    const group=visibleGuides(editor).filter(g=>picked.has(g.id)&&!g.locked);
    for(const axis of ["x","y"] as const){
      const members=group.filter(g=>g.axis===axis);
      if(!members.length)continue;
      const origin=axis===main.axis?main.position:members[0].position;
      const at=origin+p[axis]-start[axis];
      const hit=editor.snapping.point({...p,[axis]:at},e.altKey,[],axis,[...picked]);
      delta[axis]=Math.min(extent(axis)-Math.max(...members.map(g=>g.position)),
        Math.max(-Math.min(...members.map(g=>g.position)),hit[axis]-origin));
    }
    paintCustom();
    readout(main.axis==="x"?"left":"top",main.position+delta[main.axis],e,main.name);
    return true;
  }
  function endCustom(e:PointerEvent){
    if(!moving||moving.pointer!==e.pointerId)return false;
    const {delta}=moving;
    moving=undefined;clearReadout();
    if(delta.x||delta.y)void submit(all().map(g=>picked.has(g.id)&&!g.locked?
      {...g,position:Math.min(extent(g.axis),coord(g.position+delta[g.axis]))}:g));
    return true;
  }
  function manage(){
    let list=structuredClone(all());
    const selected=new Set(picked), rows=h("div",{class:"guide-list"});
    const note=h("small",{attrs:{role:"status"}});
    const tool=(text:string,run:()=>void)=>h("button",{type:"button",class:"btn small",text,on:{click:run}});
    function draw(){
      rows.replaceChildren();
      for(const g of list){
        const check=h("input",{type:"checkbox",checked:selected.has(g.id),attrs:{"aria-label":"Select "+g.name}});
        check.onchange=()=>{if(check.checked)selected.add(g.id);else selected.delete(g.id);};
        const name=h("input",{type:"text",value:g.name,attrs:{maxlength:80}});
        name.oninput=()=>g.name=name.value;
        const pos=h("input",{type:"number",value:String(g.position),attrs:{min:0,max:extent(g.axis),step:"any",required:true}});
        pos.oninput=()=>g.position=pos.valueAsNumber;
        const color=h("input",{type:"color",value:g.color});
        color.oninput=()=>g.color=color.value;
        const scope=h("select",{},new Option("All slides","deck"),...editor.model.slides.map((s,i)=>new Option((i+1)+" · "+s.title,s.id)));
        scope.value=g.scope;scope.onchange=()=>g.scope=scope.value;
        const fixed=locked()||!!all().find(old=>old.id===g.id)?.locked;
        pos.disabled=scope.disabled=fixed;
        const toggle=(key:"visible"|"locked"|"snap",text:string)=>{
          const box=h("input",{type:"checkbox",checked:g[key]});
          box.onchange=()=>{g[key]=box.checked;if(key==="locked")pos.disabled=scope.disabled=fixed||g.locked;};
          return labelled(text,box);
        };
        rows.append(h("div",{class:"guide-row"},check,labelled("Name",name),labelled(label(g.axis)+" (pt)",pos),
          labelled("Color",color),labelled("Scope",scope),toggle("visible","Show"),toggle("snap","Snap"),toggle("locked","Lock")));
      }
      note.textContent=list.length?"Select rows to duplicate, reposition together or remove. Apply an unlock before moving a locked guide.":"Add horizontal or vertical guides from View.";
    }
    draw();
    const tools=h("div",{class:"guide-actions"},tool("Select all",()=>{list.forEach(g=>selected.add(g.id));draw();}),
      tool("Duplicate",()=>{
        if(locked())return;
        const copies=list.filter(g=>selected.has(g.id)).map(g=>({...g,id:crypto.randomUUID(),locked:false,
          name:(g.name+" copy").slice(0,80),position:coord((g.position+12)%extent(g.axis))}));
        list.push(...copies);selected.clear();copies.forEach(g=>selected.add(g.id));draw();
      }),tool("Delete selected",()=>{
        if(locked())return;
        list=list.filter(g=>!selected.has(g.id)||g.locked||all().some(old=>old.id===g.id&&old.locked));draw();
      }));
    openDialog({title:"Manage guides",size:"wide",body:[tools,note,rows],actions:[{label:"Apply",kind:"primary",run:async()=>{
      if(Array.from(rows.querySelectorAll("input")).some(el=>!el.reportValidity()))return;
      picked.clear();for(const id of selected)picked.add(id);
      if(JSON.stringify(list)!==JSON.stringify(all()))await submit(list);
      paintCustom();return true;
    }}]});
  }
  return {setUp,render,paint,grab,add,busy:()=>Boolean(moving||drag)};
}
