/** Work in normalized object coordinates. Only topology-preserving edits can be recorded. */
import { s } from "./kit.js";
import { localPoint, pixel, takeOver } from "./mode.js";
import { outlinePath, place, type Command, type Geometry, type Vertex } from "./scene.js";

import type { Editor, Item } from "./types.js";

export { outlineOf } from "./scene.js";
import { outlineOf } from "./scene.js";
const $ = (id:string) => document.getElementById(id) as HTMLInputElement;
const round = (n:number)=>Number(n.toFixed(5));
type Pair = ["x","y"] | ["cx","cy"] | ["dx","dy"];
export function vertices(editor:Editor, current:()=>Command|undefined,
                         record:()=>boolean, write:(g:Geometry)=>void) {
  const {surface}=editor;
  let id="", g:Geometry, layer:SVGGElement, selected=new Set<number>([0]);
  let drag: {start:{x:number;y:number}; before:Vertex[]; index:number; pair:Pair}|undefined;
  const locked = () => record() || editor.model.slide.timeline.tracks.some(t=>t.target_id===id && t.property==="geometry") || !!g.component;
  const index = () => Array.from(selected)[0]!;
  function finish() { id=""; drag=undefined; $("vertexControls").hidden=true; layer?.remove(); }
  function paint() {
    if (!id) return false;
    const c=current();
    if (!c || c.id!==id || editor.chosen().length!==1) { finish(); return false; }
    layer?.remove();
    const {width:w,height:h}=c.bounds;
    layer=s("g",{attrs:{transform:place(c,c.bounds)}});
    surface.append(layer);
    const r=5*pixel(layer);
    layer.append(s("path",{attrs:{d:outlinePath(g,w,h),fill:"none",stroke:"#137be3","stroke-width":r/3}}));
    g.vertices.forEach((v,i)=>{
      const dot=(x:number,y:number,part:string,fill:string)=>layer.append(s("circle",{attrs:{cx:w*x,cy:h*y,r,fill,
        stroke:"#fff","stroke-width":r/4,"data-vertex":i,"data-part":part,cursor:"move"}}));
      if (v.cx!==undefined) {
        const a=g.vertices[i-1]!;
        for (const [b,x,y,k] of [[a,v.cx,v.cy!,"c"],[v,v.dx,v.dy,"d"]] as const) {
          if (x===undefined || y===undefined) continue;
          layer.append(s("line",{class:"path-line",attrs:{x1:a===b?a.x*w:v.x*w,y1:b.y*h,x2:x*w,y2:y*h}}));
          dot(x,y,k,"#b54813");
        }
      }
      dot(v.x,v.y,"",selected.has(i)?"#e05524":"#137be3");
    });
    const v=g.vertices[index()]!;
    $("vertexX").value=String(round(v.x)); $("vertexY").value=String(round(v.y));
    for (const key of ["vertexAdd","vertexRemove","vertexCurve"]) $(key).disabled=locked();
    return true;
  }
  function open() {
    const item=editor.chosen()[0], c=current();
    if (!item || !c || item.locked || editor.chosen().length!==1 || !outlineOf(item))
      return editor.message("Choose an unlocked rectangle, triangle or single SDRW line or polyline.",true);
    if (!c.bounds.width || !c.bounds.height) return editor.message("Resize this object before editing vertices.",true);
    id=item.id; g=structuredClone((record() && c.geometry) || outlineOf(item)!);
    selected=new Set([0]); $("vertexControls").hidden=false;
    $("timeHint").textContent="Shift selects several vertices. X and Y are fractions of the frame. Alt bypasses snapping.";
    paint();
  }
  function change() { paint(); write(structuredClone(g)); }
  function move(dx:number,dy:number,base:Vertex[]) {
    for (const i of selected) {
      const p=base[i]!, v=g.vertices[i]!;
      v.x=round(p.x+dx); v.y=round(p.y+dy);
    }
  }
  $("vertexMove").onclick=()=>{const v=g.vertices[index()]!;move(Number($("vertexX").value)-v.x,Number($("vertexY").value)-v.y,g.vertices);change();};
  $("vertexDone").onclick=()=>{finish();editor.redraw();};
  $("vertexAdd").onclick=()=>{
    if (locked() || g.vertices.length>=64) return;
    const i=index(), a=g.vertices[i]!, b=g.vertices[(i+1)%g.vertices.length]!;
    if (!g.closed && i===g.vertices.length-1) return;
    g.vertices.splice(i+1,0,{id:crypto.randomUUID(),x:(a.x+b.x)/2,y:(a.y+b.y)/2});
    selected=new Set([i+1]); change();
  };
  $("vertexRemove").onclick=()=>{
    if (locked() || g.vertices.length<=(g.closed?3:2)) return;
    g.vertices.splice(index(),1); selected=new Set([0]);
    const v=g.vertices[0]!; delete v.cx; delete v.cy; delete v.dx; delete v.dy; change();
  };
  $("vertexCurve").onclick=()=>{
    if (locked()) return;
    const i=index()||1,p=g.vertices[i-1]!,q=g.vertices[i]!;
    if (q.cx===undefined) {q.cx=(p.x+q.x)/2;q.cy=(p.y+q.y)/2;}
    else if (q.dx===undefined) {q.dx=(p.x+2*q.x)/3;q.dy=(p.y+2*q.y)/3;}
    else {delete q.cx;delete q.cy;delete q.dx;delete q.dy;}
    change();
  };
  takeOver(surface,()=>!!id,{
    down(e) {
      const dot=(e.target as SVGElement).closest<SVGElement>("[data-vertex]");
      if (!dot) return;
      const i=Number(dot.dataset.vertex), part=dot.dataset.part;
      if (e.shiftKey && selected.has(i) && selected.size>1) { selected.delete(i);paint();return; }
      if (!selected.has(i) && !e.shiftKey) selected.clear();
      selected.add(i);
      drag={start:localPoint(layer,e),before:structuredClone(g.vertices),index:i,pair:part==="c"?["cx","cy"]:part==="d"?["dx","dy"]:["x","y"]};
      surface.setPointerCapture(e.pointerId); paint();
    },
    move(e) {
      if (!drag) return;
      const b=current()!.bounds;
      const p=editor.snapping.point(localPoint(surface,e),e.altKey,[id]);
      const at=new DOMPoint(p.x,p.y).matrixTransform(surface.getScreenCTM()!).matrixTransform(layer.getScreenCTM()!.inverse());
      const dx=(at.x-drag.start.x)/b.width, dy=(at.y-drag.start.y)/b.height;
      const [x,y]=drag.pair;
      if (x==="x") move(dx,dy,drag.before);
      else {
        const v=g.vertices[drag.index]!,orig=drag.before[drag.index]!;
        v[x]=round(orig[x]!+dx); v[y]=round(orig[y]!+dy);
      }
      paint();
    },
    up(e) {
      if (!drag) return;
      const before=drag.before;drag=undefined;
      if (e.type==="pointercancel") {g.vertices=before;paint();}
      else if (JSON.stringify(before)!==JSON.stringify(g.vertices)) change();
    },
    key(e) { if (e.key==="Escape") {e.stopImmediatePropagation();finish();editor.redraw();} },
  });
  return {open,finish,paint,active:()=>!!id, sync:()=>{
    if (!id || drag) return;
    const item=editor.chosen()[0], c=current();
    if (!item || item.id!==id || !c) return finish();
    g=structuredClone((record() && c.geometry) || outlineOf(item)!);
    if (!g) return finish();
    if (!g.vertices[index()]) selected=new Set([0]);
    paint();
  }};
}

/** The morph editor uses the same local coordinate and pointer conversion as the vertex editor.
 * Each sampled point carries its normalized arc coordinate so changing fidelity keeps the anchor. */
export type ContourPoints = [number,number,number][][];
export function correspondenceView(surface:SVGSVGElement, contours:ContourPoints, selected:number[],
  pick:(contour:number, arc:number, offset?:number[])=>void, manual=false) {
  surface.setAttribute("viewBox","-8 -8 116 116");
  const layer=s("g");
  surface.replaceChildren(layer);
  const runs=contours.map(points=>"M"+points.map(([x,y])=>[100*x,100*y].join(",")).join(" "));
  layer.append(s("path",{attrs:{d:runs.join(" "),stroke:"#147c80",fill:"#0f99802b","fill-rule":"evenodd","stroke-width":.7}}));
  contours.forEach((points,i)=>points.forEach(([x,y,arc],k)=>{
    if (k===points.length-1 && x===points[0][0] && y===points[0][1]) return;
    const active=selected[0]===i && selected[1]===arc;
    const dot=s("circle",{attrs:{cx:x*100,cy:y*100,r:active?3:1.55,
      "data-contour":i,"data-arc":arc,fill:active?"#e05524":"#157ad2",stroke:"#fff","stroke-width":.45}});
    dot.onpointerdown=e=>{dot.setPointerCapture(e.pointerId);e.preventDefault();};
    dot.onpointermove=e=>{
      if(!manual || !dot.hasPointerCapture(e.pointerId))return;
      const p=localPoint(layer,e);
      dot.setAttribute("cx",String(p.x)); dot.setAttribute("cy",String(p.y));
    };
    dot.onpointerup=e=>{
      const p=localPoint(layer,e), dx=round(p.x/100-x),dy=round(p.y/100-y);
      pick(i,arc,manual && Math.hypot(dx,dy)>.025?[dx,dy]:undefined);
    };
    layer.append(dot);
  }));
}
