/** Author references, never baked paths. Trial frames come from the native evaluator at the current revision. */
import { ApiError, h, s, replace } from "./kit.js";
import { display, frameReader, textOf, type FrameParts, type Scene } from "./scene.js";
import { correspondenceView, type ContourPoints } from "./vertices.js";
import type { Editor, MorphLink, MorphOptions, MorphRoute, Op, State, Track } from "./types.js";

export interface Trial {
  signature?:string[]; frames: FrameParts[]; messages:string[]; handles?:ContourPoints[];
  matches?: {pairs:(MorphLink & {by:string})[]; uncertain:(MorphLink & {score:number})[]; reason:string};
}
const button=(text:string, click:()=>void, id="")=>h("button",{type:"button",class:"btn small",text,id,on:{click}});
const choose=(items:string[],id="")=>h("select",{id}, ...items.map(v=>new Option(v.replaceAll("-"," "),v)));
const field=(label:string,node:HTMLElement)=>h("label",{},label,node);
const num=(value:number,min:number,max:number,step="any")=>h("input",{value:String(value),type:"number",min,max,step,required:true});
const check=(label:string,box:HTMLInputElement)=>h("label",{class:"morph-check"},box,label);
const toggle=(checked=false)=>h("input",{type:"checkbox",checked});
const options=["linear","ease-in-out","ease","ease-in","ease-out"];
export const reduced=()=> (document.getElementById("reduce") as HTMLInputElement).checked ||
  matchMedia("(prefers-reduced-motion: reduce)").matches;
const name=(state:State,id:string)=>{
  const items=state.scene.commands, i=items.findIndex(o=>o.id===id), c=items[i];
  return c ? (i+1)+". "+(c.payload.paragraphs && textOf(c.payload).slice(0,35) || c.name || c.kind) : "Unavailable";
};
export const preceding=(model:State)=>model.slides.slice(0,model.slides.findIndex(s=>s.id===model.slide.id)).reverse().find(s=>!s.hidden);

export async function openMorph(editor:Editor, view:"object"|"route"|"link"="object", track?:Track) {
  await editor.edit();
  const base=editor.model, cross=view!=="object", version=editor.version();
  if (cross && base.slides.length<2) return editor.message("Add or duplicate a slide before linking objects.",true);
  if (!cross && base.scene.commands.length<2) return editor.message("Place at least two visible objects on the slide.",true);
  const dialog=h("dialog",{id:"morphEditor",class:"morph-editor",attrs:{"aria-labelledby":"morphHeading"}});
  const form=h("form"), status=h("output",{id:"morphStatus",attrs:{"aria-live":"polite"}});
  const error=(e:unknown)=>{status.textContent=e instanceof ApiError ? e.friendly : String(e);};
  const source=choose([],"morphFrom"), dest=choose([],"morphTo");
  const sourcePage=choose([],"morphSourcePage"), destPage=choose([],"morphTargetPage");
  const panes=[s("svg"),s("svg")], preview=s("svg",{attrs:{id:"morphPreview","aria-label":"Morph preview"}});
  const scrub=h("input",{type:"range",id:"morphScrub",min:0,max:100,step:.1,value:"50",attrs:{"aria-label":"Preview progress"}});
  const duration=num(track?.duration ?? 1.2,.01,cross?60:600), delay=num(track?.delay ?? 0,0,86400);
  duration.id="morphDuration";
  const repeat=num(track?.repeat ?? 1,1,1000,"1"), trigger=choose(["after-previous","with-previous","on-click","absolute"]);
  trigger.value=track?.trigger || "after-previous";
  const easing=choose(options), mode=choose(["auto","guided","manual"],"morphMode"),
    geometry=choose(["linear","smooth","preserve"]), text=choose(["whole","word","character","custom"],"morphText"),
    rotation=choose(["shortest","cw","ccw","direct"]), space=choose(["oklab","rgb"]), fidelity=choose(["24","48","96"]);
  const px=num(.5,-2,2),py=num(.5,-2,2),path=choose(["straight","quadratic","cubic"]);
  const offsets=[0,-100,0,100].map(v=>num(v,-100000,100000)), pathInputs=h("div",{class:"morph-fields"});
  const automatic=toggle(true), before=toggle(track?.morph?.show_before), after=toggle(track?.morph?.keep_after);
  const effects=["fade","cut","hold","slide","zoom"], enter=choose(effects), exit=choose(effects);
  const matches=h("div",{id:"morphMatches"}), active=h("div",{class:"morph-actions"});
  const charts=[s("svg"),s("svg")], guide=h("div",{class:"morph-guides"}), controls=h("div",{class:"morph-actions"});
  const points=[num(0,0,95,"1"),num(0,0,95,"1"),num(0,0,1),num(0,0,1)];
  const poseTime=num(.5,.001,.999), dx=num(0,-2,2), dy=num(-.15,-2,2);
  const poseControls=h("div",{class:"morph-actions"});
  let left=base,right=base, links:MorphLink[]=[], excluded=new Set<string>(), anchors:number[][]=[],poses:number[][]=[];
  let signature:string[]|undefined, currentSignature:string[]|undefined;
  let outlines:ContourPoints[]=[[],[]], animation=0, seq=0, loading=0, frames:FrameParts[]=[], pendingLink=view==="link";
  let read=frameReader(left.scene,right.scene);
  let editing:MorphLink|undefined;
  const stop=()=>{ cancelAnimationFrame(animation); animation=0; };
  function invalidate() {
    stop(); seq++; frames=[]; preview.replaceChildren(); status.textContent="Preview to check these settings.";
  }
  function pathFields() {
    const labels=path.value==="quadratic"?["Bend X","Bend Y"]:path.value==="cubic"?["Start X","Start Y","End X","End Y"]:[];
    replace(pathInputs,...labels.map((v,i)=>field(v,offsets[i])));
  }
  function load(settings:MorphOptions) {
    mode.value=settings.mode || "auto"; geometry.value=settings.geometry || "linear"; text.value=settings.text || "whole";
    rotation.value=settings.direction || "shortest"; space.value=settings.space || "oklab"; fidelity.value=String(settings.fidelity||48);
    px.value=String(settings.pivot?.[0]??.5);py.value=String(settings.pivot?.[1]??.5);
    path.value=settings.path?.length===4?"cubic":settings.path?"quadratic":"straight";
    offsets.forEach((v,i)=>v.value=String(settings.path?.[i]??[0,-100,0,100][i]));
    signature=settings.signature; currentSignature=undefined;
    anchors=structuredClone(settings.anchors||[]); poses=structuredClone(settings.poses||[]); pathFields();
  }
  function settings():MorphOptions {
    const count=path.value==="straight"?0:path.value==="quadratic"?2:4;
    return {mode:mode.value, geometry:geometry.value, text:text.value, direction:rotation.value, space:space.value,
      fidelity:Number(fidelity.value), pivot:[+px.value,+py.value], ...(count?{path:offsets.slice(0,count).map(n=>+n.value)}:{}),
      ...((anchors.length||poses.length)?{signature:signature||currentSignature}:{}), ...(anchors.length?{anchors}:{}), ...(poses.length?{poses}:{})};
  }
  const link=()=>links.find(v=>v.from===source.value && v.to===dest.value);
  function confirm() {
    if(!source.value || !dest.value) return;
    links=links.filter(l=>l.from!==source.value && !(l.to===dest.value && left.slide.object_ids.includes(l.from)));
    links.push({from:source.value,to:dest.value,options:settings()});
    excluded.delete(source.value);excluded.delete(dest.value);editing=link();pendingLink=false;
  }
  function route():MorphRoute {
    const selected=link();
    if(selected) selected.options=settings();
    const staged=pendingLink && source.value && dest.value && !selected ?
      [...links.filter(l=>l.from!==source.value && !(l.to===dest.value && left.slide.object_ids.includes(l.from))),
       {from:source.value,to:dest.value,options:settings()}] : links;
    // Geometry guides belong to one pair only. Persist them on the link, never on every automatic match.
    const {anchors:unused,poses:ignored,signature:guard,...global}=settings();
    return {...global, automatic:automatic.checked,links:staged,exclude:[...excluded],easing:easing.value,
            enter:enter.value,exit:exit.value};
  }
  function showGuides() {
    guide.hidden=mode.value==="auto" && text.value!=="custom";
    poseControls.hidden=mode.value!=="manual";
    if(guide.hidden) return;
    charts.forEach((chart,i)=>correspondenceView(chart,outlines[i],[+points[i].value,+points[i+2].value],(contour,arc,offset)=>{
      points[i].value=String(contour);points[i+2].value=String(arc);
      if(offset){dx.value=String(offset[0]);dy.value=String(offset[1]);addPose();}
      else showGuides();
    },!i && mode.value==="manual"));
    replace(controls,...[anchors,poses].flatMap((rows,k)=>rows.map((row,i)=>button(
      (k?"Pose ":"Anchor ")+row.join(" / ")+" ×",()=>{rows.splice(i,1);invalidate();showGuides();}))));
  }
  function addPose(){
    if(!form.reportValidity())return;
    poses.push([+points[0].value,+points[2].value,+poseTime.value,+dx.value,+dy.value]);
    invalidate();showGuides();
  }
  function highlight(){
    [left,right].forEach((state,i)=>display(panes[i],state.scene,{selection:new Set([(i?dest:source).value])}));
    if(cross){
      const disabled=excluded.has(source.value)||excluded.has(dest.value);
      replace(active,button(link()?"Update link":"Link pair",()=>{confirm();void trial(true);},"morphLink"),
        button(disabled?"Include pair":"Exclude pair",()=>{
          for(const id of [source.value,dest.value]) if(id) disabled?excluded.delete(id):excluded.add(id);
          links=links.filter(l=>!excluded.has(l.from)&&!excluded.has(l.to)); editing=undefined;pendingLink=false;
          highlight();void trial(true);
        }),button("Remove link",()=>{
          links=links.filter(l=>l!==link());pendingLink=false;void trial(true);
        }));
    }
  }
  function selectPair(x:string,y:string) {
    if(editing)editing.options=settings();
    source.value=x;dest.value=y; editing=link();
    invalidate();outlines=[[],[]];points.forEach(p=>p.value="0");
    if(cross) load(link()?.options || right.slide.transition.morph || {});
    else if(!track || x!==track.target_id || y!==track.morph?.to) {anchors=[];poses=[];signature=undefined;}
    highlight();showGuides();void trial(false);
  }
  function list(result:Trial) {
    if(!result.matches)return;
    const {pairs,uncertain,reason}=result.matches;
    const row=(p:MorphLink,label:string)=>button(name(left,p.from)+" → "+name(right,p.to)+" · "+label,()=>selectPair(p.from,p.to));
    const inactive=links.filter(l=>left.slide.object_ids.includes(l.from) && !pairs.some(p=>p.from===l.from && p.to===l.to));
    replace(matches,reason,...pairs.map(p=>row(p,p.by)),...inactive.map(p=>row(p,"linked · hidden at this cue")),
      ...uncertain.map(p=>row(p,"uncertain "+Math.min(100,Math.round(p.score*100))+"% · select to link")));
  }
  function seek(){
    const frame=frames[Math.round((frames.length-1)*Number(scrub.value)/100)];
    if(frame)display(preview,read(frame));
  }
  async function trial(full:boolean, play=false, handlesOnly=false){
    if(!form.reportValidity())return;
    if(!full && (!source.value || !dest.value || source.value===dest.value)){
      status.textContent="Choose two different visible objects.";return;
    }
    const token=++seq;stop();
    try {
      if(!handlesOnly) status.textContent="Checking correspondence…";
      const r=await editor.api.post<Trial>("/previews/morph",{...version,source:left.slide.id,destination:right.slide.id,
        from:source.value,to:dest.value,route:full,duration:+duration.value,easing:easing.value,options:full?route():settings(),handlesOnly});
      if(!dialog.open || token!==seq)return;
      if(r.handles){currentSignature=r.signature;outlines=r.handles;showGuides();}
      if(handlesOnly)return;
      frames=r.frames;read=frameReader(left.scene,right.scene);list(r);highlight();
      status.textContent=r.messages.length?"Fallback · "+r.messages.join(" "):r.matches?.reason ||
        (full?r.matches!.pairs.length+" matched · "+r.matches!.uncertain.length+" unconfirmed":"Geometry verified for sampled frames");
      if(reduced()){scrub.value="100";seek();return;}
      if(!play){seek();return;}
      const start=performance.now();
      let previous=-1;
      const tick=(now:number)=>{
        const u=Math.max(0,Math.min(1,(now-start)/(1000*Number(duration.value))));
        const index=Math.round(u*(frames.length-1));
        if(index!==previous){scrub.value=String(u*100);seek();previous=index;}
        if(u<1)animation=requestAnimationFrame(tick);
      };
      tick(start);
    }catch(e){if(token===seq)error(e);}
  }
  const ids=[...editor.selection].slice(cross?-1:-2);
  const apply=button(cross?"Save transition":track?"Update morph":"Add to timeline",()=>void save(),"saveMorph");
  apply.classList.add("primary");
  async function pages(reverse=false){
    const token=++loading;
    invalidate();outlines=[[],[]];replace(matches);
    if(cross && sourcePage.value===destPage.value){
      status.textContent="Choose two different slides.";apply.disabled=true;return;
    }
    const previousFrom=dest.value, previousTo=source.value;
    apply.disabled=true;
    const get=(id:string)=>id===base.slide.id?base:editor.api.get<State>("/document",{slide:id});
    try{
      const states=await Promise.all([get(sourcePage.value),get(destPage.value)]);
      if(token!==loading||!dialog.open)return;
      if(states.some(st=>st.generation!==version.generation||st.revision!==version.revision))
        throw Error("The deck changed. Close this window and reopen Morph.");
      [left,right]=states;
      const transition=right.slide.transition, spec=transition.morph || {};
      if(cross) {
        links=structuredClone(spec.links||[]);excluded=new Set(spec.exclude||[]);
        automatic.checked=spec.automatic!==false;enter.value=spec.enter||spec.unmatched||"fade";exit.value=spec.exit||spec.unmatched||"fade";
        duration.value=String(transition.kind==="morph"&&transition.duration||1.2);
      }
      easing.value=(cross?spec.easing:track?.easing)||"ease-in-out";
      if(!easing.value)easing.value="linear";
      [source,dest].forEach((el,i)=>{
        const state=i?right:left;
        replace(el,...state.scene.commands.map(c=>new Option(name(state,c.id),c.id)));
      });
      const chooseId=(state:State,id?:string,skip?:string)=>state.scene.commands.find(c=>c.id===id && c.id!==skip)?.id ||
        state.scene.commands.find(c=>c.id!==skip)?.id || "";
      const x=chooseId(left,reverse?previousFrom:track?.target_id || ids[0]);
      const y=chooseId(right,reverse?previousTo:track?.morph?.to || links.find(l=>l.from===x)?.to || ids[1],x);
      source.value=x;dest.value=y; editing=link();
      load(cross?link()?.options || spec:track?.morph || {});
      if(reverse && cross){pendingLink=true;confirm();}
      highlight();showGuides();apply.disabled=false;
      if(cross && x && y) await trial(false,false,true);
      if(token===loading) await trial(cross);
    }catch(e){error(e);}
  }
  function reverse(){
    if(cross){
      [sourcePage.value,destPage.value]=[destPage.value,sourcePage.value];
      void pages(true);return;
    }
    [source.value,dest.value]=[dest.value,source.value];
    signature=signature?.slice().reverse(); currentSignature=currentSignature?.slice().reverse();
    anchors=anchors.map(([i,j,x,y])=>[j,i,y,x]);
    if(poses.length){
      poses=poses.map(([i,x,t,dx,dy])=>{
        const anchor=anchors.find(v=>v[1]===i && v[3]===x);
        return [anchor?.[0]??i,anchor?.[2]??x,1-t,dx,dy];
      });
    }
    if(path.value==="cubic")for(const i of [0,1]) [offsets[i].value,offsets[i+2].value]=[offsets[i+2].value,offsets[i].value];
    if(["cw","ccw"].includes(rotation.value))rotation.value=rotation.value==="cw"?"ccw":"cw";
    [before.checked,after.checked]=[after.checked,before.checked];
    highlight();void trial(false);
  }
  async function save(){
    if(!form.reportValidity()||apply.disabled)return;
    const current=()=>editor.model.generation===version.generation && editor.model.revision===version.revision;
    try {
      if(!current())throw Error("The deck changed. Reopen Morph before saving.");
      let op:Op;
      if(cross){
        if(pendingLink || anchors.length || poses.length)confirm();
        op={op:"set_transition",slide_id:right.slide.id,transition:{...right.slide.transition,
          kind:"morph",duration:+duration.value,morph:route()}};
      }else{
        if(!source.value || !dest.value || source.value===dest.value)throw Error("Choose two different visible objects.");
        const tracks=base.slide.timeline.tracks;
        const next={...track,effect:"morph",property:"morph",target_id:source.value,
          morph:{...settings(),to:dest.value,show_before:before.checked,keep_after:after.checked},
          duration:+duration.value,delay:+delay.value,repeat:+repeat.value,trigger:trigger.value,easing:easing.value,
          order:track?.order??(1+Math.max(-1,...tracks.map(t=>t.order??0))),
          keyframes:track?.keyframes || [{offset:0,value:0},{offset:1,value:1}]};
        op=track?{op:"set_animation_sequence",slide_id:base.slide.id,tracks:tracks.map(t=>t.id===track.id?next:t)}
          :{op:"add_animation",slide_id:base.slide.id,track:next};
      }
      apply.disabled=true;
      await editor.edit(()=>{if(!current())throw Error("Reopen Morph after editing.");return [op];}, {}, cross?undefined:[dest.value]);
      if(editor.model.revision===version.revision)throw Error(document.getElementById("status")?.textContent || "Unable to apply morph.");
      dialog.close();
      if(cross && right.slide.id!==editor.model.slide.id)await editor.switchTo(right.slide.id);
    }catch(e){error(e);}finally{apply.disabled=false;}
  }
  source.onchange=()=>selectPair(source.value,dest.value); dest.onchange=()=>selectPair(source.value,dest.value);
  for(const el of [sourcePage,destPage]){
    replace(el,...base.slides.map((s,i)=>new Option((i+1)+". "+s.title+(s.hidden?" (hidden)":""),s.id)));
    el.onchange=()=>{invalidate();pendingLink=view==="link";void pages();};
  }
  sourcePage.value=destPage.value=base.slide.id;
  const other=base.slides.find(s=>s.id!==base.slide.id);
  if(view==="route")sourcePage.value=(preceding(base)||other)!.id;
  if(view==="link")destPage.value=(base.slides[base.slides.findIndex(s=>s.id===base.slide.id)+1]||other)!.id;
  panes.forEach((pane,i)=>pane.addEventListener("click",e=>{
    const id=(e.target as Element).closest("[data-object]")?.getAttribute("data-object");
    if(id)selectPair(i?source.value:id,i?id:dest.value);
  }));
  poseControls.append(field("Time",poseTime),field("Δ X",dx),field("Δ Y",dy),button("Add pose",addPose));
  guide.append(h("p",{text:"Pick matching vertices on both outlines, or enter contour numbers and arc fractions. In manual mode, drag a source point to add a pose."}),
    h("div",{class:"morph-panes"},...charts),h("div",{class:"morph-actions"},
      ...["From contour","To contour","From arc","To arc"].map((label,i)=>field(label,points[i])),
      button("Anchor",()=>{if(form.reportValidity()){anchors.push(points.map(p=>+p.value));invalidate();showGuides();}},"addMorphAnchor")),
    poseControls,controls,button("Reset guides",()=>{anchors=[];poses=[];signature=undefined;invalidate();showGuides();}));
  const fields=h("div",{class:"morph-fields"},
    field("Seconds",duration),field("Easing",easing),!cross&&field("Start",trigger),!cross&&field("Delay",delay),!cross&&field("Repeat",repeat),
    field("Correspondence",mode),field("Geometry",geometry),field("Text grouping",text),field("Rotation",rotation),field("Colour space",space),
    field("Fidelity",fidelity),field("Motion path",path),field("Pivot X",px),field("Pivot Y",py),
    cross&&field("Unpaired entry",enter),cross&&field("Unpaired exit",exit));
  const controlsPanel=h("div",{class:"morph-config"},fields,pathInputs,
    cross?check("Match automatically",automatic):[check("Show target before",before),check("Keep source after",after)],guide);
  controlsPanel.onchange=()=>{
    invalidate();pathFields();showGuides();
    const token=seq;
    window.setTimeout(()=>{if(dialog.open && token===seq)void trial(cross && guide.hidden===true);},160);
  };
  scrub.oninput=()=>{stop();seek();};
  const picks=h("div",{class:"morph-panes"},...[source,dest].map((el,i)=>h("div",{},
    cross&&field(i?"Destination slide":"Source slide",i?destPage:sourcePage),field(i?"Destination object":"Source object",el),panes[i])));
  form.append(h("header",{},h("h2",{id:"morphHeading",text:cross?"Morph between slides":"Morph to object"}),
    button("Reverse morph",reverse,"reverseMorph"),button("Cancel",()=>dialog.close()),apply),
    h("div",{class:"morph-body"},h("div",{},picks,cross&&active,cross&&matches,preview,scrub,
      h("div",{class:"morph-actions"},button("Preview pair",()=>void trial(false,true),"previewMorphPair"),
        cross&&button("Preview transition",()=>void trial(true,true),"previewMorphRoute"),status)),controlsPanel));
  form.onsubmit=e=>{e.preventDefault();void save();};
  dialog.onclose=()=>{stop();seq++;dialog.remove();};
  dialog.append(form);document.body.append(dialog);dialog.showModal();await pages();
}
