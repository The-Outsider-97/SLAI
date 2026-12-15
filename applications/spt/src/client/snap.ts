/** Slide coordinates everywhere. Candidate extraction and indexing run once per gesture. */
import { h, labelled, openDialog, s } from "./kit.js";
import { pixel } from "./mode.js";
import { outlineOf, type Bounds, type Command, type Scene, type Geometry } from "./scene.js";
import type { Editor } from "./types.js";

export interface Margins { top: number; right: number; bottom: number; left: number; visible: boolean }
export type Axis = "x" | "y";
export interface Guide {
  id:string; axis:Axis; position:number; scope:string; name:string; color:string;
  visible:boolean; locked:boolean; snap:boolean;
}
interface Point { x:number; y:number }
interface Edge { a:Point; b:Point }
interface Target { at:number; kind:string; rank:number; edge?:Edge; label?:string }
interface Match extends Target { delta:number; score:number; key:string; point?:Point; how:"core"|"edge" }
export interface Request {
  box: Bounds; ids?:string[]; guides?:string[]; axis?:Axis; free?:boolean;
  handle?:Point; anchor?:Point; move?:Point; resize?:boolean;
}
const axes:Axis[] = ["x","y"];
const length = (axis:Axis)=>axis==="x"?"width":"height";
const other = (axis:Axis):Axis=>axis==="x"?"y":"x";
const axisEnd = (box:Bounds,axis:Axis)=>box[axis]+box[length(axis)];
const input=(id:string)=>document.getElementById(id) as HTMLInputElement;
export const REACH=6;
const switches = {
  margins:"Margins", slide:"Slide edges and centers", edges:"Object edges", centers:"Object centers",
  vertices:"Vertices, midpoints and vector edges", text:"Text baselines", spacing:"Smart spacing and dimensions",
  feedback:"Show smart guides",
};
export const defaults = {master:true, grid:true, step:8, guides:true, margins:true, slide:true, edges:true,
  centers:true, vertices:true, text:true, spacing:true, feedback:true, reach:REACH};
type Settings = typeof defaults;
type Toggle = keyof typeof switches;

export function snapSettings() {
  const prefs = {...defaults};
  const key = "spt.snap.1";
  try {
    const saved=JSON.parse(localStorage.getItem(key)||"{}");
    for (const k of Object.keys(defaults) as (keyof Settings)[]) {
      const v=saved[k];
      if (typeof v==="boolean" && typeof prefs[k]==="boolean") Object.assign(prefs,{[k]:v});
    }
    if (Number.isFinite(saved.reach)) prefs.reach=Math.max(1,Math.min(20,saved.reach));
    if (Number.isFinite(saved.step)) prefs.step=Math.max(1,Math.min(360,saved.step));
  } catch { /* Optional local preferences. */ }
  const save=()=>{try {localStorage.setItem(key,JSON.stringify(prefs));}catch { /* session only */ }};
  for(const [id,k] of [["snap","grid"],["snapLines","master"],["snapGuides","guides"]] as const){
    const box=input(id);box.checked=prefs[k];
    box.addEventListener("change",()=>{prefs[k]=box.checked;save();});
  }
  input("gridStep").value=String(prefs.step);
  input("gridStep").addEventListener("change",()=>{prefs.step=Math.round(Math.max(1,Math.min(360,input("gridStep").valueAsNumber||8)));save();});
  input("snapOptions").onclick=()=>{
    const fields=(Object.keys(switches) as Toggle[]).map(k=>({k,box:h("input",{type:"checkbox",checked:prefs[k],id:"snap-"+k})}));
    const reach=h("input",{type:"number",value:String(prefs.reach),attrs:{min:1,max:20,step:1}});
    openDialog({title:"Snapping",body:[h("div",{class:"snap-options"},...fields.map(({k,box})=>labelled(switches[k],box))),
      labelled("Sensitivity (screen pixels)",reach),h("small",{text:"Hold Alt while dragging to bypass all snapping."})],
      actions:[{label:"Apply",kind:"primary",run:()=>{
        if(!reach.reportValidity()||!Number.isFinite(reach.valueAsNumber))return undefined;
        prefs.reach=reach.valueAsNumber; for(const {k,box} of fields)prefs[k]=box.checked;save();return true;
      }}]});
  };
  return prefs;
}

function matrix(c:Command,b=c.bounds) {
  const t=c.transform;
  return new DOMMatrix().translateSelf(b.x,b.y).rotateSelf(t.rotation).skewXSelf(t.skew_x).skewYSelf(t.skew_y).scaleSelf(t.scale_x,t.scale_y);
}
function corners(c:Command,b=c.bounds) {
  const m=matrix(c,b);
  return [[0,0],[b.width,0],[b.width,b.height],[0,b.height]].map(([x,y])=>m.transformPoint({x,y}));
}
export function outline(c:Command,b=c.bounds):Bounds {
  const p=corners(c,b);
  return span(p.map(v=>v.x),p.map(v=>v.y));
}
function span(xs:number[],ys:number[]):Bounds {
  const x=Math.min(...xs),y=Math.min(...ys);
  return {x,y,width:Math.max(...xs)-x,height:Math.max(...ys)-y};
}
export const union=(boxes:Bounds[])=>span(boxes.flatMap(b=>[b.x,b.x+b.width]),boxes.flatMap(b=>[b.y,b.y+b.height]));
export const shifted=(box:Bounds,dx:number,dy:number):Bounds=>({...box,x:box.x+dx,y:box.y+dy});
export const atPoint=(p:Point):Bounds=>({x:p.x,y:p.y,width:0,height:0});
export function visibleGuides(editor:Editor) {
  return editor.model.guides.filter(g=>g.scope==="deck"||g.scope===editor.model.slide.id);
}

/** Endpoints and midpoints remain distinct from the flattened curve used for projection. */
function geometry(c:Command) {
  const m=matrix(c), {width:w,height:h}=c.bounds, points:Point[]=[], edges:Edge[]=[];
  const project=(x:number,y:number)=>m.transformPoint({x:x*w,y:y*h});
  const shape=c.geometry||outlineOf(c);
  if (!shape && c.payload.shape==="ellipse") {
    const circle=(i:number)=>project(.5+.5*Math.cos(Math.PI*i/32),.5+.5*Math.sin(Math.PI*i/32));
    for(let i=0;i<64;i++){if(i%8===0)points.push(circle(i));edges.push({a:circle(i),b:circle(i+1)});}
  } else if (shape) {
    for(const g of [shape,...(c.payload.contours||[])] as Geometry[]) {
      const vs=g.vertices;
      for(let i=0;i<vs.length;i++){
        const a=vs[i], b=vs[i+1]||(g.closed?vs[0]:undefined);
        let last=project(a.x,a.y);
        points.push(last);
        if(!b)continue;
        const steps=b.cx===undefined?2:24;
        for(let j=1;j<=steps;j++){
          const t=j/steps,u=1-t;
          const interpolate=(q:Axis,r:"cx"|"cy",d:"dx"|"dy")=>b[r]===undefined?u*a[q]+t*b[q]:
            b[d]===undefined?u*u*a[q]+2*t*u*b[r]!+t*t*b[q]:
            u**3*a[q]+3*u*u*t*b[r]!+3*t*t*u*b[d]!+t**3*b[q];
          const next=project(interpolate("x","cx","dx"),interpolate("y","cy","dy"));
          if(j===steps/2)points.push(next);
          edges.push({a:last,b:next});last=next;
        }
      }
    }
  } else {
    const pts=corners(c);
    pts.forEach((a,i)=>{const b=pts[(i+1)%4];points.push(a,{x:(a.x+b.x)/2,y:(a.y+b.y)/2});edges.push({a,b});});
  }
  return {points,edges};
}
function baseline(c:Command) {
  if(!c.payload.paragraphs || c.transform.rotation || c.transform.skew_y)return;
  const font=Number(c.style.font_size)||24, pad=Number(c.style.padding??(c.kind==="shape"?6:0));
  const line=font*(Number(c.style.line_spacing)||1.15), alignment=c.style.vertical_align;
  const free=Math.max(0,c.bounds.height-2*pad-c.payload.paragraphs.length*line);
  const offset=alignment==="middle"?free/2:alignment==="bottom"?free:0;
  return c.bounds.y+c.transform.scale_y*(pad+offset+line/2+.32*font);
}
function nearest(p:Point,{a,b}:Edge){
  const x=b.x-a.x,y=b.y-a.y;
  const t=Math.max(0,Math.min(1,((p.x-a.x)*x+(p.y-a.y)*y)/(x*x+y*y||1)));
  return {x:a.x+t*x,y:a.y+t*y};
}
const distanceLabel=(n:number)=>Number(n.toFixed(2))+" pt";
const along=(box:Bounds,axis:Axis)=>[box[axis],box[axis]+box[length(axis)]/2,axisEnd(box,axis)];

/** Sorted axis indexes and a sparse grid for geometry. Large spans use a separate overflow list. */
class Grid<T> {
  private buckets=new Map<string,T[]>();
  private large:T[]=[];
  private cell(n:number){return Math.floor(n/64);}
  add(value:T,a:Point,b=a) {
    const x0=this.cell(Math.min(a.x,b.x)), y0=this.cell(Math.min(a.y,b.y));
    const x1=this.cell(Math.max(a.x,b.x)), y1=this.cell(Math.max(a.y,b.y));
    if(![x0,x1,y0,y1].every(Number.isSafeInteger)||(x1-x0+1)*(y1-y0+1)>128){this.large.push(value);return;}
    for(let x=x0;x<=x1;x++)for(let y=y0;y<=y1;y++){
      const key=x+","+y;
      if(!this.buckets.has(key))this.buckets.set(key,[]);
      this.buckets.get(key)!.push(value);
    }
  }
  near(p:Point,r:number,visit:(value:T)=>void) {
    const x0=this.cell(p.x-r),y0=this.cell(p.y-r),x1=this.cell(p.x+r),y1=this.cell(p.y+r);
    if(![x0,x1,y0,y1].every(Number.isSafeInteger)||(x1-x0+1)*(y1-y0+1)>256) this.buckets.forEach(bucket=>bucket.forEach(visit));
    else for(let x=x0;x<=x1;x++)for(let y=y0;y<=y1;y++)this.buckets.get(x+","+y)?.forEach(visit);
    this.large.forEach(visit);
  }
}
function lower<T>(values:T[],get:(v:T)=>number,n:number){
  let a=0,b=values.length;
  while(a<b){const m=(a+b)>>>1;if(get(values[m])<n)a=m+1;else b=m;}
  return a;
}

export class SnapIndex {
  private lines:Record<Axis,Target[]>={x:[],y:[]};
  private sizes:Record<Axis,number[]>={x:[],y:[]};
  private ordered:Record<Axis,Bounds[]>={x:[],y:[]};
  private points=new Grid<Point>();
  private segments=new Grid<Edge>();
  private anchors:Point[]=[];
  private base?:number;
  private remembered:Partial<Record<Axis,string>>={};
  readonly moving:Bounds[]=[];
  constructor(scene:Scene,margins:Margins|null,guides:Guide[],private settings:Settings,
              excluded:string[]=[],skipGuides:string[]=[],shown=true) {
    const omit=new Set(excluded),p=settings;
    const add=(axis:Axis,at:number,kind:string,rank:number,edge?:Edge)=>this.lines[axis].push({at,kind,rank,edge});
    for(const axis of axes){
      const size=scene.canvas[length(axis)];
      if(p.slide)for(const v of [0,size/2,size])add(axis,v,"slide",3);
      if(p.margins&&margins?.visible){
        if(!skipGuides.includes(axis==="x"?"margin-left":"margin-top"))add(axis,axis==="x"?margins.left:margins.top,"margin",1);
        if(!skipGuides.includes(axis==="x"?"margin-right":"margin-bottom"))add(axis,size-(axis==="x"?margins.right:margins.bottom),"margin",1);
      }
    }
    if(shown&&p.guides)for(const g of guides)if(g.visible&&g.snap&&!skipGuides.includes(g.id))add(g.axis,g.position,"guide",0);
    for(const c of scene.commands){
      const b=outline(c);
      if(omit.has(c.id)){
        this.moving.push(b);
        if(p.vertices)this.anchors.push(...geometry(c).points.slice(0,128));
        if(p.text&&excluded.length===1)this.base=baseline(c);
        continue;
      }
      if(p.vertices){
        const {points,edges}=geometry(c);
        for(const v of points)this.points.add(v,v);
        for(const edge of edges)this.segments.add(edge,edge.a,edge.b);
      }
      if(p.text){
        const y=baseline(c);
        if(y!==undefined)add("y",y,"baseline",2,{a:{x:b.x,y},b:{x:b.x+b.width,y}});
      }
      for(const axis of axes){
        if(p.spacing){this.ordered[axis].push(b);this.sizes[axis].push(b[length(axis)]);}
        along(b,axis).forEach((at,i)=>{
          if(i===1?!p.centers:!p.edges)return;
          const a={x:b.x,y:b.y},end={x:b.x+b.width,y:b.y+b.height};
          a[axis]=end[axis]=at;
          add(axis,at,i===1?"center":"edge",i===1?4:3,{a,b:end});
        });
      }
    }
    for(const axis of axes){
      this.lines[axis].sort((a,b)=>a.at-b.at||a.rank-b.rank);
      this.ordered[axis].sort((a,b)=>a[axis]-b[axis]||a[other(axis)]-b[other(axis)]);
      this.sizes[axis].sort((a,b)=>a-b);
    }
  }

  private spacing(box:Bounds,axis:Axis,reach:number,offer:(t:Target,anchor:number)=>void){
    const cross=other(axis),list=this.ordered[axis],start=box[axis],end=axisEnd(box,axis);
    const i=lower(list,b=>b[axis],start),before:Bounds[]=[],after:Bounds[]=[];
    const overlaps=(b:Bounds)=>b[cross]<=axisEnd(box,cross)&&axisEnd(b,cross)>=box[cross];
    for(let n=i-1;n>=0&&n>=i-128&&before.length<2;n--){
      const b=list[n];if(axisEnd(b,axis)<=start+reach&&overlaps(b))before.push(b);
    }
    for(let n=i;n<list.length&&n<i+128&&after.length<2;n++){
      const b=list[n];if(b[axis]>=end-reach&&overlaps(b))after.push(b);
    }
    const emit=(from:number,at:number,gap:number,anchor:number)=>{
      if(gap<0||Math.abs(at-anchor)>reach)return;
      const a={x:box.x+box.width/2,y:box.y+box.height/2},b={...a};
      a[axis]=from;b[axis]=at;
      offer({at,kind:"gap",rank:2,label:distanceLabel(gap),edge:{a,b}},anchor);
    };
    if(before.length&&after.length){
      const left=axisEnd(before[0],axis),gap=(after[0][axis]-left-box[length(axis)])/2;
      emit(left,left+gap,gap,start);
    }
    if(before.length===2){
      const gap=before[0][axis]-axisEnd(before[1],axis),from=axisEnd(before[0],axis);
      emit(from,from+gap,gap,start);
    }
    if(after.length===2){
      const gap=after[1][axis]-axisEnd(after[0],axis),from=after[0][axis];
      emit(from,from-gap,gap,end);
    }
  }

  resolve(q:Request,unit:number) {
    const p=this.settings,box=q.box,reach=p.reach*unit,limit=reach*1.5;
    const best:Partial<Record<Axis,Match>>={};
    if(q.free||!p.master){this.remembered={};return {dx:0,dy:0,hits:[] as (Match & {axis:Axis})[]};}
    for(const axis of axes){
      if(q.axis&&axis!==q.axis)continue;
      const offer=(target:Target,at:number,how:Match["how"]="edge")=>{
        const delta=target.at-at, key=target.kind+":"+target.at+":"+how,held=this.remembered[axis]===key;
        if(Math.abs(delta)>(held?limit:reach))return;
        const score=Math.abs(delta)/unit+target.rank*.24-(held?p.reach*.55:0);
        const b=best[axis];
        if(!b||score<b.score-1e-6||Math.abs(score-b.score)<1e-6&&key<b.key)
          best[axis]={...target,key,score,delta,how};
      };
      const list=this.lines[axis];
      const search=(at:number,how:Match["how"],baselineOnly=false)=>{
        for(let i=lower(list,t=>t.at,at-limit);i<list.length&&list[i].at<=at+limit;i++){
          const t=list[i];if(!baselineOnly||t.kind==="baseline"||t.kind==="guide")offer(t,at,how);
        }
      };
      const pos=q.handle?.[axis]??box[axis];
      search(pos,"edge");
      if(!q.handle&&box[length(axis)]){
        search(pos+box[length(axis)]/2,"core");search(axisEnd(box,axis),"edge");
        if(axis==="y"&&this.base!==undefined&&q.move)search(this.base+q.move.y,"core",true);
        if(p.spacing)this.spacing(box,axis,limit,offer);
      }
      if(q.resize&&q.anchor&&p.spacing){
        const from=q.anchor[axis],size=Math.abs(pos-from),sizes=this.sizes[axis];
        const i=lower(sizes,n=>n,size);
        for(const v of [sizes[i-1],sizes[i]])if(v!==undefined)
          offer({kind:"size",rank:2,at:from+Math.sign(pos-from)*v,label:distanceLabel(v)},pos);
      }
      if(p.grid&&!best[axis])offer({at:Math.round(pos/p.step)*p.step,rank:8,kind:"grid"},pos);
    }
    if(!q.axis&&p.vertices){
      const points=q.handle?[q.handle]:q.move&&this.anchors.length?this.anchors.map(a=>({x:a.x+q.move!.x,y:a.y+q.move!.y})):
        [{x:box.x,y:box.y},{x:box.x+box.width,y:box.y},{x:box.x,y:box.y+box.height},{x:box.x+box.width,y:box.y+box.height}];
      let score=Infinity;
      for(const a of points){
        const offer=(point:Point,edge?:Edge)=>{
          const dx=point.x-a.x,dy=point.y-a.y,d=Math.hypot(dx,dy);
          const key=edge?"segment:"+edge.a.x+","+edge.a.y:"point:"+point.x+","+point.y;
          const held=this.remembered.x===key;
          const value=d/unit+(edge?Math.max(1.2,p.reach*.5):.1)-(held?p.reach*.55:0);
          if(d>(held?limit:reach)||value>=score)return;
          if(axes.some(axis=>best[axis]&&best[axis]!.kind!=="grid"&&Math.abs(best[axis]!.delta)<.001 &&
            Math.abs(point[axis]-a[axis])>.001))return;
          if(axes.some(axis=>best[axis]?.kind==="guide"&&best[axis]!.score<=value+.5))return;
          if(axes.every(axis=>best[axis]&&best[axis]!.kind!=="grid")&&
             Math.hypot(best.x!.delta,best.y!.delta)/unit+(edge?0:.5)<value)return;
          score=value;
          for(const axis of axes)best[axis]={how:"edge",kind:edge?"segment":"point",at:point[axis],key,
            delta:point[axis]-a[axis],rank:1,score,point,edge};
        };
        this.points.near(a,limit,v=>offer(v));
        this.segments.near(a,limit,v=>offer(nearest(a,v),v));
      }
    }
    this.remembered={x:best.x?.key,y:best.y?.key};
    return {dx:best.x?.delta??0,dy:best.y?.delta??0,hits:axes.flatMap(axis=>best[axis]?[{axis,...best[axis]!}]:[])};
  }
}

export function clearHits(surface:SVGSVGElement){surface.querySelector(":scope > .snap-guides")?.remove();}
export function snapping(editor:Editor,scene:()=>Scene) {
  const prefs=snapSettings(), surface=editor.surface;
  let index:SnapIndex|undefined, source:Scene|undefined, key="";
  function clear(){index=undefined;source=undefined;clearHits(surface);}
  for(const event of ["pointerup","pointercancel","lostpointercapture","dragleave","drop"])
    surface.addEventListener(event,clear,true);
  function targets(ids:string[]=[],guides:string[]=[]){
    const current=scene(),signature=ids.join(",")+"|"+guides.join(",");
    if(!index||source!==current||signature!==key){
      source=current;key=signature;
      index=new SnapIndex(current,editor.model.margins,visibleGuides(editor),prefs,ids,guides,input("showGuides").checked);
    }
    return index;
  }
  function resolve(q:Request) {
    const unit=pixel(surface), result=targets(q.ids,q.guides).resolve(q,unit);
    clearHits(surface);
    if(prefs.feedback&&result.hits.length){
      const layer=s("g",{class:"snap-guides",attrs:{"aria-hidden":"true"}}),{width,height}=scene().canvas;
      for(const {axis,at,point,how,edge,label,kind} of result.hits){
        if(point&&axis==="y")continue;
        if(!point&&kind!=="gap"&&kind!=="grid")layer.append(s("line",{class:"snap-line "+how,
          attrs:axis==="x"?{x1:at,x2:at,y1:0,y2:height}:{y1:at,y2:at,x1:0,x2:width}}));
        if(edge)layer.append(s("line",{class:"snap-target",attrs:{x1:edge.a.x,y1:edge.a.y,x2:edge.b.x,y2:edge.b.y}}));
        if(point)layer.append(s("circle",{class:"snap-dot",attrs:{cx:point.x,cy:point.y,r:4*unit}}));
        if(label)layer.append(s("text",{class:"snap-measure",text:label,attrs:{
          x:(edge?(edge.a.x+edge.b.x)/2:q.box.x)+5*unit,y:(edge?(edge.a.y+edge.b.y)/2:q.box.y)-6*unit,"font-size":12*unit}}));
      }
      surface.append(layer);
    }
    return result;
  }
  function point(p:Point,free:boolean,ids:string[]=[],axis?:Axis,guides?:string[]){
    const {dx,dy}=resolve({box:atPoint(p),handle:p,ids,axis,free,guides});
    return {x:p.x+dx,y:p.y+dy};
  }
  function move(ids:string[],x:number,y:number,free:boolean){
    const boxes=targets(ids).moving;
    if(!boxes.length)return {dx:x,dy:y};
    const result=resolve({box:shifted(union(boxes),x,y),ids,move:{x,y},free});
    return {dx:x+result.dx,dy:y+result.dy};
  }
  return {resolve,point,move,clear,prefs};
}
export type Snapping=ReturnType<typeof snapping>;
