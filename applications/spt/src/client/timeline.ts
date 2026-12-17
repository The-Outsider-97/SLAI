/** Keyframe authoring edits native tracks. Scrubbing asks the same compiler as the show. */
import { h, s } from "./kit.js";
import { EASINGS, legsOf, pointsOf, type Options as PathOptions, type Point } from "./path.js";
import { display, type Scene, type Command, type Geometry } from "./scene.js";
import { openMorph } from "./morph.js";
import type { Editor, Key, Track, Op, Item } from "./types.js";
import { outlineOf, vertices } from "./vertices.js";
import { localPoint } from "./mode.js";
import { keyTools } from "./keytools.js";


const $ = (id:string)=>document.getElementById(id) as HTMLInputElement;
const select = (id:string)=>document.getElementById(id) as HTMLSelectElement;
const n=(id:string)=>Number($(id).value);
const close=(a:number,b:number)=>Math.abs(a-b)<=.00005;
const round=(a:number)=>Number(a.toFixed(5));
const axes=["x","y","width","height","scale_x","scale_y","rotation","pivot_x","pivot_y","opacity"];
const lettering=["font_size","font_weight","font_family","text_color","italic","underline","strike","letter_spacing","line_spacing","paragraph_spacing"];
const styleMap: Record<string,string>={fill_color:"fill",stroke_color:"stroke",text_color:"color"};
const defaults: Record<string,any>={font_family:"Arial",font_size:24,font_weight:400,opacity:1,stroke_width:1,stroke_color:"#26394a",
  fill_color:"#427865",text_color:"#172c25",italic:false,underline:false,strike:false,line_spacing:1.15,pivot_x:.5,pivot_y:.5};
type Patch = Partial<Command>[];
interface PathInfo {ok:boolean; problem:string|null; recipe:boolean}
interface Preview {core?:Patch; paths?:Record<string,PathInfo>; starts: Record<string,number>; duration:number; frame:Patch; frames:Patch[]; step:number}

export function timeline(editor:Editor, finish:()=>void, stopFX:()=>void, handles:()=>void, editPath:()=>void) {
  const panel=$("timeline"),prop=select("timeProp"),scrub=$("scrub"),key=$("timeKey"),record=$("timeRecord");
  let time=0, slide="", target="", displayed:Scene|undefined, raf=0, seq=0, starts:Record<string,number>={}, duration=0;
  let draft="";
  let keys!:ReturnType<typeof keyTools>;     // group editing of keys (keytools.ts), made once the timeline functions below exist
  /** The property layer at the playhead (what keys set, without paths or effects on top), and each path's health. */
  let core:Patch=[], pathInfo:Record<string,PathInfo>={}, pathSel:{id:string;leg:number}|undefined;
  const identity=()=>[target,prop.value,time].join("/");
  key.oninput=()=>{draft=identity();keepKey();};
  let previous="", playing=false, lastProp="", lastTrack="", moved=false;
  const open=()=>!panel.hidden;
  const recording=()=>open() && record.checked;
  const single=()=>editor.chosen().length===1?editor.chosen()[0]:undefined;
  const scene=()=>displayed || editor.model.scene;
  const command=()=>scene().commands.find(c=>c.id===single()?.id);
  /** Where a key is recorded from: the object without its motion path or effects, so they are never counted twice. */
  const source=()=>(core.find(c=>c.id===single()?.id) as Command|undefined) ?? command();
  const tracks=()=>editor.model.slide.timeline.tracks;
  const find=(p:string,id=single()?.id)=>tracks().find(t=>t.target_id===id && t.effect==="keyframe" && t.property===p);
  const start=(t:Track)=>starts[t.id]??t.delay??0;
  const at=(t:Track,k:Key)=>start(t)+k.offset*(t.duration??1);
  const selected=(t?:Track)=>t?.keyframes?.find(k=>close(at(t,k),time));
  const msg=(text:string)=>{$("timeHint").textContent=text;};
  const vertex=vertices(editor,command,recording,(g:Geometry)=>{
    const item=single()!;
    if (recording()) void apply({geometry:g});
    else void editor.edit([{op:"update_element",element_id:item.id,updates:{payload:{...item.payload,geometry:g}}}]);
  });
  const base=(item:Item,p:string,c=editor.model.scene.commands.find(x=>x.id===item.id))=>{
    if (p==="geometry") return c?.geometry || outlineOf(item);
    const value=(c?.bounds as any)?.[p] ?? (c?.transform as any)?.[p] ?? c?.style[styleMap[p]||p];
    if (p==="font_weight" && c?.style.bold && !value) return 700;
    return value ?? defaults[p] ?? 0;
  };
  function position(t:number) {
    const before=time;
    time=round(Math.max(0,Math.min(1e9,t)));
    if(before!==time) draft="";
    const end=Math.max(time,duration,n("timeDuration")||3,.05);
    scrub.max=String(end); scrub.value=String(time); $("timeValue").value=String(time);
    $("playhead").style.left="calc("+100*time/end+"% + "+9*(1-time/end)+"rem)";
  }
  function stop() {
    cancelAnimationFrame(raf); playing=false; seq++;
  }
  function reset() {
    stop(); vertex.finish(); displayed=undefined; core=[]; pathSel=undefined; record.checked=false; draft=""; position(0);
    panel.classList.remove("recording");
  }
  function hide() { reset(); panel.hidden=true; editor.redraw(); }
  function show() {
    if (open()) return hide();
    finish(); stopFX(); panel.hidden=false; previous=""; changed();
  }
  function draw(parts:Patch) {
    const source=editor.model.scene, map=new Map(source.commands.map(c=>[c.id,c]));
    displayed={...source,commands:parts.map(p=>({...map.get(p.id!)!,...p}) as Command).filter(c=>c.payload)};
    display(editor.surface,displayed,playing?{}:{selection:editor.selection});
    if (!playing) { handles(); vertex.sync(); }
  }
  function curve() {
    $("customEase").hidden=$("timeEase").value!=="custom";
    const v=$("curveCoords").value.split(",").map(Number);
    if(v.length!==4 || !v.every(Number.isFinite)) return;
    const [a,b,x,y]=[v[0]*100,100-v[1]*100,v[2]*100,100-v[3]*100];
    $("easeGraph").replaceChildren(s("path",{attrs:{d:"M0 100 L"+a+" "+b+" M100 0 L"+x+" "+y,stroke:"#89949e"}}),
      s("path",{attrs:{d:"M0 100 C"+[a,b,x,y,100,0].join(" "),fill:"none",stroke:"#1873ba","stroke-width":3}}),
      ...[0,2].map(i=>s("circle",{attrs:{cx:v[i]*100,cy:100-v[i+1]*100,r:7,fill:"#d05c26","data-curve":i}})));
  }
  function controls(sync=false) {
    const item=single(), p=prop.value, t=find(p), k=selected(t);
    const can=!!item && !item.locked;
    const geometry=p==="geometry";
    const group=keys?.selected()>0;
    $("timeAdd").disabled=!can; $("timeDelete").disabled=!k && !group; $("timeDuplicate").disabled=!k && !group;
    $("timeMove").disabled=$("timeNew").disabled=!group && (!k || k.offset===0 || k.offset===1);
    $("timeMode").textContent=recording()?"Recording keys at "+time+" s":"Base editing";
    if(document.activeElement!==$("timeNew")) $("timeNew").value=String(time);
    const hasPath=!!item && tracks().some(x=>x.target_id===item.id && x.effect==="path");
    if (pathSel && (!item || pathSel.id!==item.id || !hasPath)) pathSel=undefined;
    $("timePath").disabled=!hasPath; $("timeConvert").disabled=!hasPath || !can;
    $("timeToPath").disabled=!can || !(find("x") && find("y"));
    if (pathSel) {   // a waypoint of the path is selected: the same buttons edit it
      $("timeMove").disabled=$("timeNew").disabled=$("timeDelete").disabled=false;
      if(document.activeElement!==$("timeNew")) $("timeNew").value=String(arrival(pathSel.id,pathSel.leg));
    }
    $("timeApply").disabled=!t; $("timeSingle").disabled=!t; $("vertices").disabled=!can || !outlineOf(item!);
    record.disabled=!can;
    if (sync || lastProp!==p || lastTrack!==(t?.id||"")) {
      lastProp=p; lastTrack=t?.id||"";
      if (t) {
        $("timeDuration").value=String(t.duration??1); $("timeDelay").value=String(t.delay||0);
        $("timeTrigger").value=t.trigger||"absolute"; $("timeRepeat").value=String(t.repeat||1);
        $("timeDirection").value=t.direction||"direct"; $("timeRelative").checked=!!t.relative;
        $("timeSpace").value=t.space||"oklab"; $("timeFade").checked=!!t.crossfade;
        $("timePX").value=String(t.pivot?.[0]??.5);$("timePY").value=String(t.pivot?.[1]??.5);
      }
    }
    if (t) {
      const current=k || t.keyframes?.filter(f=>at(t,f)<=time).at(-1);
      $("timeEase").value=current?.easing || t.easing || "linear";
      $("curveCoords").value=(current?.curve || t.curve || [.25,.1,.25,1]).join(",");
    }
    curve();
    let val=k?.value ?? (item?base(item,p,source()):"");
    if (item && !k && t?.relative && typeof val==="number") val=round(val-base(item,p));
    key.disabled=geometry || !can;
    if (draft!==identity()) {
    key.type=geometry || /color|font_family|italic|underline|strike/.test(p)?"text":"number";
    key.step="any"; key.value=String(geometry?"Use Vertices":typeof val==="number"?round(val):val);
    key.placeholder=["strike","italic","underline"].includes(p)?"true or false":"";
    $("timeColor").hidden=!p.endsWith("color");
    if (p.endsWith("color")) $("timeColor").value=String(val).slice(0,7);
    }
    panel.classList.toggle("recording",recording());
    if (!vertex.active()) msg(pathSel?"Path point "+(pathSel.leg+1)+" · Move key sets when it is reached, Delete key removes the point, Edit path changes where it goes.":!can?"Select one unlocked object.":recording()?"Recording changes on "+item!.name+" at "+time+" s. Uncheck to edit the base object.":"Base editing · Set key records the value above. Select a diamond to edit its key.");
  }
  function rows() {
    const root=$("timeRows");
    const collapsed=new Set([...root.querySelectorAll("details:not([open])")].map(x=>(x as HTMLElement).dataset.id));
    root.replaceChildren();
    const needle=$("timeFilter").value.trim().toLowerCase();
    for(const item of editor.model.slide.elements) {
      const named=!needle || item.name.toLowerCase().includes(needle);
      const mine=tracks().filter(t=>t.target_id===item.id && (named || t.property.replaceAll("_"," ").includes(needle) || (t.effect||"").includes(needle)));
      if (!mine.length) continue;
      const group=h("details",{open:!collapsed.has(item.id),data:{id:item.id}},h("summary",{text:item.name}));
      root.append(group);
      const effects=new Map<string,HTMLDetailsElement>();
      for (const t of mine) {
        const label=t.effect||"effect";
        if (!effects.has(label)) {
          const id=item.id+label;
          const el=h("details",{open:!collapsed.has(id),data:{id}},h("summary",{text:label==="keyframe"?"Properties":label}));
          effects.set(label,el);group.append(el);
        }
        if (t.effect==="path") {   // the path's x, y and turn tracks are one row: its keys are the waypoints
          if (t.property==="path_x") effects.get(label)!.append(pathRow(item,t));
          continue;
        }
        const row=h("div",{class:"time-track flagged"+(t.muted?" muted":"")});
        const play=h("button",{text:t.property.replaceAll("_"," "),type:"button",title:"Preview "+t.property});
        play.onclick=()=>void run(t.id,true);
        if(t.morph) {
          play.title="Preview morph · select a diamond to edit";
          play.textContent="Morph → "+(editor.model.slide.elements.find(el=>el.id===t.morph!.to)?.name || "target");
        }
        row.append(play);
        const flags=(label:string,title:string,on:boolean,toggle:()=>void)=>{
          const b=h("button",{type:"button",class:"track-flag",text:label,title,attrs:{"aria-pressed":String(on),"aria-label":title}});
          b.onclick=toggle; return b;
        };
        row.append(flags("M",t.muted?"Unmute "+t.property:"Mute "+t.property+" (kept, but not played)",!!t.muted,()=>void keys.flag([t.id],{muted:!t.muted})));
        if (t.effect!=="keyframe") row.append(h("span",{class:"track-flag-gap"}));
        else row.append(flags("S",t.sync?"Leave synchronized group":"Synchronize with this object's other keyframe tracks",!!t.sync,()=>{
          const mates=tracks().filter(x=>x.target_id===item.id && x.effect==="keyframe").map(x=>x.id);
          void keys.flag(mates,{sync:t.sync?null:"sync"});
        }));
        const lane=h("div",{class:"key-lane"});
        row.append(lane);
        const frames=t.keyframes||[];
        const shown=t.effect==="keyframe"?frames:frames.filter((_,i)=>!i || i===frames.length-1);
        for (const k of shown) {
          const when=round(at(t,k));
          const marker=h("button",{class:"time-key",type:"button",title:t.property+" · "+when+" s",
            attrs:{"aria-label":t.property+" key "+when+" seconds"},css:{left:(100*when/Number(scrub.max))+"%"}});
          const pick=(when:number)=>{
            vertex.finish(); editor.select([item.id]);editor.paintSelection();prop.value=t.property;
            void seek(when,true);
          };
          if (t.effect==="keyframe") keys.marker(marker,lane,t,frames.indexOf(k),pick);
          else marker.onclick=()=>{
            if(t.morph){void openMorph(editor,"object",t);return;}
            void run(t.id,true);
          };
          lane.append(marker);
        }
        effects.get(label)!.append(row);
      }
    }
    keys.prune();
  }
  const nMax=()=>Number(scrub.max);
  const pathTrack=(id:string)=>tracks().find(x=>x.target_id===id && x.effect==="path" && x.property==="path_x");
  const pathIds=(id:string)=>tracks().filter(x=>x.target_id===id && x.effect==="path").map(x=>x.id).join(",");
  const route=(id:string)=>pointsOf(tracks(),id,editor.model.scene.canvas);
  /** When a waypoint is reached, in slide seconds. */
  function arrival(id:string,leg:number) {
    const track=pathTrack(id), {points,options}=route(id), l=legsOf(points,options).find(x=>x.index===leg && !x.back);
    return track && l ? round(start(track)+l.end) : 0;
  }
  /** Change the route through the path operation, so x, y and turning always move together. */
  async function reroute(id:string,change:(points:Point[],options:PathOptions)=>Point[]|string) {
    const {points,options}=route(id), next=change(points.map(p=>({...p})),options);
    if (typeof next==="string") {rows();return msg(next);}
    await editor.edit([{op:"set_motion_path",slide_id:editor.model.slide.id,element_id:id,points:next,...options}]);
  }
  function movePathKey(id:string,leg:number,when:number) {
    const track=pathTrack(id);
    if (!track) return;
    void reroute(id,(points,options)=>{
      const l=legsOf(points,options).find(x=>x.index===leg && !x.back)!;
      const seconds=round(when-start(track)-l.start);
      if (seconds<.05) return "A point needs at least 0.05 s after the one before it.";
      points[leg]!.duration=seconds;
      return points;
    });
  }
  function pathRow(item:Item,t:Track) {
    const info=pathInfo[item.id], {points,options}=route(item.id);
    const row=h("div",{class:"time-track"});
    const play=h("button",{text:"Path"+(info && !info.ok?" ⚠":""),type:"button",
      title:info && !info.ok?"Out of step, so its keys are not editable here: "+info.problem+". Convert it to keyframes to edit it.":"Preview the motion path · its keys are the waypoints"});
    play.onclick=()=>void run(pathIds(item.id),true);
    const lane=h("div",{class:"key-lane"});
    row.append(play,lane);
    const legs=info && !info.ok?[]:legsOf(points,options);
    for (const l of legs) {
      const when=round(start(t)+l.end), name=l.back?"Path return "+(l.index+1):"Path point "+(l.index+1);
      const marker=h("button",{class:"time-key path-key"+(l.back?" back":""),type:"button",title:name+" · "+when+" s",
        attrs:{"aria-label":name+" at "+when+" seconds"},css:{left:(100*when/Number(scrub.max))+"%"}});
      marker.onclick=()=>{
        if (moved) {moved=false;return;}
        vertex.finish(); editor.select([item.id]);editor.paintSelection();
        pathSel=l.back?undefined:{id:item.id,leg:l.index};
        void seek(when,true);
      };
      if (!l.back) {
        marker.onpointerdown=e=>{moved=false;marker.setPointerCapture(e.pointerId);};
        marker.onpointermove=e=>{
          if (!marker.hasPointerCapture(e.pointerId)) return;
          const bounds=lane.getBoundingClientRect();
          moved=true;marker.style.left=100*Math.max(0,Math.min(1,(e.clientX-bounds.left)/bounds.width))+"%";
        };
        marker.onpointerup=()=>{
          if (moved) {pathSel={id:item.id,leg:l.index};movePathKey(item.id,l.index,parseFloat(marker.style.left)*nMax()/100);}
          window.setTimeout(()=>{moved=false;},0);
        };
        marker.onpointercancel=()=>{moved=false;rows();};
      }
      lane.append(marker);
    }
    return row;
  }
  const endpoint=()=>"/previews/"+editor.model.slide.id+"/motion";
  async function seek(t:number,sync=false) {
    stop();const token=seq;
    position(t);
    try {
      const result=await editor.api.get<Preview>(endpoint(),{...editor.version(),at:time});
      if (seq!==token || !open()) return;
      starts=result.starts;duration=result.duration;core=result.core||[];pathInfo=result.paths||{};
      position(time);draw(result.frame);controls(sync);position(time);rows();
    } catch(e) { if(seq===token) msg(String(e)); }
  }
  async function run(track?:string, restart=false) {
    stop();vertex.finish(); stopFX();const token=seq;
    try {
      const data=await editor.api.get<Preview>(endpoint(),{...editor.version(),track,reduce:$("reduce").checked});
      if(token!==seq || !open()) return;
      let begin=performance.now(),from=restart||time>=data.duration?0:time;
      const loop=keys.loop();
      if (loop && loop.to>loop.from+.05) from=Math.max(loop.from,Math.min(time,loop.to));      // loop a range: start inside it
      playing=true;
      let last=-1;
      const tick=(now:number)=>{
        if(token!==seq) return;
        if (loop && loop.to>loop.from+.05 && from+(now-begin)/1000>=Math.min(loop.to,data.duration)) {begin=now;from=loop.from;}
        const t=Math.max(0,Math.min(from+(now-begin)/1000,data.duration));
        const i=Math.min(data.frames.length-1,Math.floor(t/data.step+1e-8));
        if (i!==last) {position(t);draw(data.frames[i]);last=i;}
        if(t<data.duration || (loop && loop.to>loop.from+.05)) raf=requestAnimationFrame(tick);
        else {playing=false;controls();}
      };
      raf=requestAnimationFrame(tick);
    } catch(e) { msg(String(e)); }
  }
  function changed() {
    if (!open()) return;
    const item=single(), id=item?.id||"";
    if (slide!==editor.model.slide.id || target!==id) {
      reset(); slide=editor.model.slide.id;target=id;previous="";
      const properties=[...axes];
      if(item?.kind==="shape" || (item?.kind==="sdrw" && outlineOf(item))) properties.push("fill_color","stroke_color","stroke_width");
      if(item?.kind==="shape" && item.payload.shape==="rectangle" && !item.payload.geometry) properties.push("corner_radius");
      if(item && ["shape","text"].includes(item.kind)) properties.push(...lettering);
      if(item && outlineOf(item)) properties.push("geometry");
      prop.replaceChildren(...properties.map(k=>new Option(k.replaceAll("_"," "),k)));
    }
    const version=slide+":"+editor.model.revision+":"+id;
    if (previous!==version) {previous=version;displayed=undefined;void seek(time,true);}
    else if (!playing) {controls();vertex.sync();}
  }
  const sequence=(list:Track[]):Op=>({op:"set_animation_sequence",slide_id:editor.model.slide.id,tracks:list.map((t,order)=>({...t,order}))});
  function timing(t:Track) {
    t.duration=n("timeDuration"); t.repeat=n("timeRepeat"); t.delay=n("timeDelay"); t.trigger=$("timeTrigger").value;
    if (t.property.endsWith("color")) t.space=$("timeSpace").value;
    if (t.property==="rotation") t.direction=$("timeDirection").value;
    if (["x","y","rotation"].includes(t.property)) t.relative=$("timeRelative").checked;
    if (["rotation","width","height","scale_x","scale_y"].includes(t.property)) t.pivot=[n("timePX"),n("timePY")];
    if (t.property==="font_family") t.crossfade=$("timeFade").checked;
  }
  function frame(value:any,offset:number):Key {
    const easing=$("timeEase").value;
    return {offset,value,easing,...(easing==="custom"?{curve:$("curveCoords").value.split(",").map(Number)}:{})};
  }
  function operations(values:Record<string,any>):Op[] {
    const item=single();
    if(!item || item.locked) throw Error("Select an unlocked object.");
    const list=structuredClone(tracks()), ops:Op[]=[];
    const implicit=$("timeLock").checked && ("scale_x" in values || "scale_y" in values);
    if (implicit) values.scale_x=values.scale_y=values.scale_x??values.scale_y;
    for(const [p,value] of Object.entries(values)) {
      let t=list.find(t=>t.target_id===item.id && t.property===p && t.effect==="keyframe");
      if (!t) {
        t={id:crypto.randomUUID(),target_id:item.id,property:p,effect:"keyframe",order:list.length,easing:"linear"};
        timing(t);
        const initial=t.relative?0:base(item,p);
        if(p==="geometry" && !item.payload.geometry && item.kind==="shape")
          ops.push({op:"update_element",element_id:item.id,updates:{payload:{...item.payload,geometry:initial}}});
        t.keyframes=[frame(initial,0),frame(initial,1)];
        list.push(t);
      }
      if(p===prop.value || implicit) timing(t);
      const offset=Number(((time-start(t))/(t.duration||1)).toFixed(9));
      if(offset<0 || offset>1) throw Error("Set a time within this track, or extend its duration.");
      const index=t.keyframes!.findIndex(f=>Math.abs(f.offset-offset)<1e-8 || close(at(t!,f),time));
      const next=frame(value,offset);
      if(index<0) t.keyframes!.push(next); else t.keyframes![index]={...next,offset:t.keyframes![index].offset};
      t.keyframes!.sort((a,b)=>a.offset-b.offset);
    }
    return [...ops,sequence(list)];
  }
  async function apply(values:Record<string,any>) {
    try {
      const changes=operations(values), item=single(), before=editor.model.revision;
      draft="";
      const work=editor.edit(changes);
      if (item) for (const p of Object.keys(values)) void editor.draft.applied("keyframe:"+item.id+":"+p,before,work);   // the key is in the document now
      await work;
    }
    catch(e) { msg(String(e)); }
  }
  /** A key value being typed is kept on disk until it is set, so a crash does not lose it. */
  function keepKey() {
    const item=single(), p=prop.value, slideId=editor.model.slide.id;
    if (!item || !open() || p==="geometry") return;
    editor.draft.put("keyframe:"+item.id+":"+p,()=>{
      if (single()?.id!==item.id || prop.value!==p) return null;
      const value=p==="font_family"||p.endsWith("color")?key.value:["strike","italic","underline"].includes(p)?["yes","true","1","on"].includes(key.value.toLowerCase()):key.valueAsNumber;
      if (typeof value==="number" && !Number.isFinite(value)) return null;
      try { return {kind:"keyframe" as const,slide:slideId,ops:operations({[p]:value}),summary:"Keyframe "+p.replaceAll("_"," ")+" of “"+item.name+"” at "+time+" s"}; }
      catch { return null; }
    });
  }
  /** Convert ordinary canvas gestures and inspector edits to keys before the transaction is sent. */
  function capture(ops:Op[]):Op[] {
    if (!recording() || !ops.length || ops.some(o=>o.op==="set_animation_sequence")) return ops;
    const c=source(), item=single();
    if (!c || !item) throw Error("Select one object to edit keyframes.");
    const values:Record<string,any>={};
    const current=(p:string)=>{
      const t=find(p), key=selected(t);
      if (key) return key.value;
      const value=base(item,p,c);
      return t?.relative ? value-base(item,p) : value;
    };
    for(const op of ops) {
      const o=op as any;
      if (o.op==="arrange_elements" && o.mode==="move" && o.element_ids.length===1 && o.element_ids[0]===item.id) {
        for (const [k,d] of [["x",o.dx],["y",o.dy]] as const) if (d) values[k]=Number(current(k))+d;
      } else if (o.op==="rotate_elements" && o.element_ids.length===1 && o.element_ids[0]===item.id) values.rotation=Number(current("rotation"))+o.delta;
      else if (o.op==="update_element" && o.element_id===item.id) {
        const {style,bounds,...other}=o.updates;
        if (style) for(const [k,v] of Object.entries(style)) {
          if(item.style[k]===v) continue;
          const channel=Object.keys(styleMap).find(p=>styleMap[p]===k)||k;
          if (![...lettering,"stroke_color","stroke_width","opacity","fill_color"].includes(channel)) throw Error("Exit keyframe editing to change "+k+".");
          values[channel]=v;
        }
        if (bounds) for(const [k,v] of Object.entries(bounds)) {
          const value=Number(v);
          if (!close(value,(c.bounds as any)[k]) && !close(value,(item.bounds as any)[k]))
            values[k]=value;
        }
        if(Object.keys(other).length) throw Error("Exit keyframe editing to change base properties.");
      } else if (o.op==="set_text") throw Error("Exit keyframe editing to change the words.");
      else throw Error("Turn off recording before editing the base slide.");
    }
    return Object.keys(values).length?operations(values):[];
  }
  async function changeKey(t:Track,k:Key,when?:number,copy=false) {
    const list=structuredClone(tracks());
    const track=list.find(x=>x.id===t.id)!,frames=track.keyframes!;
    const i=frames.findIndex(x=>x.offset===k.offset);
    if(when===undefined) {
      if(frames.length===2) list.splice(list.indexOf(track),1);
      else if (i===0 || i===frames.length-1) {msg("Keep endpoint keys. Delete an interior key or remove the track in Animation sequence.");return;}
      else frames.splice(i,1);
    } else {
      const offset=Number(((when-start(t))/(t.duration??1)).toFixed(9));
      if (offset<=0 || offset>=1 || frames.some(f=>close(f.offset,offset))) {rows();msg("Choose a free time between the end keys.");return;}
      if (!copy) frames.splice(i,1);
      frames.push({...k,offset});frames.sort((a,b)=>a.offset-b.offset);
      position(when);
    }
    await editor.edit([sequence(list)]);
  }
  $("timeAdd").onclick=()=>{
    const p=prop.value;
    const value=p==="geometry"?(command()?.geometry||outlineOf(single()!)):p==="font_family"||p.endsWith("color")?key.value:
      ["strike","italic","underline"].includes(p)?["yes","true","1","on"].includes(key.value.toLowerCase()):key.valueAsNumber;
    if(typeof value==="number" && !Number.isFinite(value)) return msg("Enter a number for this property.");
    draft="";record.checked=true;
    void apply({[p]:value});
  };
  $("timeMove").onclick=()=>{
    const track=find(prop.value)!, when=$("timeNew").valueAsNumber;
    if (!Number.isFinite(when)) return msg("Enter a new time in seconds.");
    if (keys.selected()) return void keys.moveTo(when);      // the selected keys move together, the earliest to this time
    if (pathSel) return movePathKey(pathSel.id,pathSel.leg,when);
    void changeKey(track,selected(track)!,when);
  };
  $("timeDuplicate").onclick=()=>{
    if (keys.selected()) return void keys.duplicate();
    const t=find(prop.value)!,k=selected(t)!;
    const next=t.keyframes!.find(f=>f.offset>k.offset) || t.keyframes!.at(-2)!;
    void changeKey(t,k,(at(t,k)+at(t,next))/2,true);
  };
  $("timeDelete").onclick=()=>{
    if (keys.selected() && !pathSel) return void keys.remove();
    if (pathSel) {
      const {id,leg}=pathSel; pathSel=undefined;
      return void reroute(id,points=>points.filter((_,i)=>i!==leg));   // the last point removes the path
    }
    const t=find(prop.value)!;void changeKey(t,selected(t)!);
  };
  $("timePath").onclick=()=>editPath();
  const convert=(op:string)=>{
    const item=single();
    if (!item) return;
    pathSel=undefined;
    void editor.edit([{op,slide_id:editor.model.slide.id,element_id:item.id}]);
  };
  $("timeConvert").onclick=()=>convert("convert_path_to_keyframes");
  $("timeToPath").onclick=()=>convert("convert_keyframes_to_path");
  $("timeApply").onclick=()=>{
    const list=structuredClone(tracks()), t=list.find(t=>t.id===find(prop.value)?.id);
    if (!t) return;
    const k=selected(t);
    if(k) { const i=t.keyframes!.indexOf(k);t.keyframes![i]=frame(k.value,k.offset); }
    timing(t);void editor.edit([sequence(list)]);
  };
  $("timeSingle").onclick=()=>void run(find(prop.value)?.id,true);
  const mine=()=>{const id=single()?.id;return id?tracks().filter(t=>t.target_id===id).map(t=>t.id).join(","):undefined;};
  $("timePlay").onclick=()=>void run($("isolateObj").checked?mine():undefined);
  $("timeRestart").onclick=()=>void run($("isolateObj").checked?mine():undefined,true);
  $("timePause").onclick=()=>{stop();controls();};
  $("timeStop").onclick=()=>{reset();editor.redraw();controls();};
  $("timeClose").onclick=hide;
  $("openTimeline").onclick=$("timelineField").onclick=show;
  $("timeZoom").oninput=()=>{$("timeWidth").style.width=(n("timeZoom")*100)+"%";};
  $("timeColor").oninput=()=>{draft=identity();key.value=$("timeColor").value;};
  $("timeValue").onchange=()=>void seek(n("timeValue"));
  $("timeDuration").onchange=()=>{position(time);rows();};
  let scrubFrame=0;
  scrub.oninput=()=>{cancelAnimationFrame(scrubFrame);scrubFrame=requestAnimationFrame(()=>void seek(n("scrub")));};
  record.onchange=()=>{vertex.finish(); if (!record.checked){stop();displayed=undefined;editor.redraw();controls();}else void seek(time);};
  prop.onchange=()=>{vertex.finish();controls(true);};
  $("vertices").onclick=()=>{prop.value="geometry";controls(true);vertex.open();};
  select("timeEase").replaceChildren(...EASINGS.map(([v,title])=>new Option(title,v)));
  $("timeEase").onchange=$("curveCoords").oninput=curve;
  const graph=document.getElementById("easeGraph") as unknown as SVGSVGElement;
  let handle=-1;
  graph.onpointerdown=e=>{
    const dot=(e.target as SVGElement).dataset.curve;
    if(dot!==undefined) {handle=Number(dot);graph.setPointerCapture(e.pointerId);}
  };
  graph.onpointermove=e=>{
    if(handle<0)return;
    const point=localPoint(graph,e),values=$("curveCoords").value.split(",").map(Number);
    values[handle]=round(Math.min(1,Math.max(0,point.x/100)));
    values[handle+1]=round(1-point.y/100);
    $("curveCoords").value=values.join(",");curve();
  };
  graph.onpointercancel=graph.onpointerup=()=>{handle=-1;};
  keys=keyTools(editor,{tracks,start,time:()=>time,max:nMax,seek,rows,msg,single,position});
  function view(){return {timeline:open(),time,timeZoom:n("timeZoom")};}
  function restore(v:{timeline?:boolean;time?:number;timeZoom?:number}){
    $("timeZoom").value=String(v.timeZoom||1);
    $("timeWidth").style.width=(n("timeZoom")*100)+"%";
    if(!v.timeline)return;
    panel.hidden=false;previous="";slide="";changed();
    if(v.time)void seek(v.time,true);
  }
  return {changed,hide,open,scene,capture,recording,paint:vertex.paint,stop,reset,view,restore};
}
