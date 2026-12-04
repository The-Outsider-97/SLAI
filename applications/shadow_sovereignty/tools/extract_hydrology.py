"""Derive REVIEW CANDIDATES from blue ink within the immutable land mask.
Offline only: numpy, scipy, Pillow, scikit-image, shapely. Original assets untouched.
Each feature retains its source pixels, allowing reversible display suppression.
"""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from skimage.measure import find_contours
from shapely.geometry import Polygon, LineString
HERE=Path(__file__).resolve().parent.parent;data=HERE/'data';maps=HERE/'assets'/'maps';reg=json.loads((data/'geography.json').read_text());w,h=reg['width'],reg['height']
rgb=np.array(Image.open(maps/'albedo-2048.png').convert('RGB').resize((w,h),Image.Resampling.LANCZOS))
ids=np.array(Image.open(data/'ids-regions.png').convert('RGB')).astype('uint32');ids=ids[:,:,0]+256*ids[:,:,1]+65536*ids[:,:,2]
ocean=next(f['id'] for f in reg['features'] if f['type']=='ocean');land=ids!=ocean
r,g,b=rgb.astype(float).transpose(2,0,1)
water=land&(b>r*1.23)&(g>r*1.13)&(b>65)&(r<130)
labels,n=ndi.label(water,np.ones((3,3)));features=[];suppressed=np.zeros((h,w),bool);rejected=0

def runs(cells):
 a=sorted(map(int,cells));result=[]
 for i in a:
  if result and result[-1][0]+result[-1][1]==i:result[-1][1]+=1
  else:result.append([i,1])
 return result

def coordinates(seq):return [[round((x+.5)/w*360-180,7),round(90-(y+.5)/h*180,7)] for x,y in seq]
def add(kind,seq,cells):
 global features
 if len(seq)<(3 if kind=='lake' else 2) or not len(cells):return
 fid=50000+len(features);features.append(dict(id=fid,key=f'source-water-{fid}',type=kind,name='',description='Unverified water-ink tracing from the supplied albedo. Review geometry before treating it as a canonical water feature.',visible=True,labels=True,deleted=False,status='candidate',parents=[],sourceRaster=runs(cells),geometry=dict(type='Polygon' if kind=='lake' else 'LineString',coordinates=coordinates(seq))))
 suppressed.flat[cells]=True
for k,sl in enumerate(ndi.find_objects(labels),1):
 if sl is None:continue
 yy,xx=np.nonzero(labels[sl]==k);yy+=sl[0].start;xx+=sl[1].start;cells=yy*w+xx
 if len(cells)<3:rejected+=1;continue
 # Wide compact water components are lakes; narrow components are river paths.
 crop=np.pad(labels[sl]==k,1);distance=ndi.distance_transform_edt(crop)
 if distance.max()>=2.5 and len(cells)>15:
  contours=find_contours(crop.astype(float),.5);contour=max(contours,key=len);seq=[(x+sl[1].start-1,y+sl[0].start-1) for y,x in contour]
  poly=Polygon(seq).simplify(.35,preserve_topology=True)
  if poly.is_valid and not poly.is_empty and poly.geom_type=='Polygon':
   add('lake',list(poly.exterior.coords)[:-1],cells);continue
 sk=skeletonize(crop);sy,sx=np.nonzero(sk);nodes={(int(x+sl[1].start-1),int(y+sl[0].start-1)) for y,x in zip(sy,sx)}
 adj={p:[(p[0]+dx,p[1]+dy) for dx in [-1,0,1] for dy in [-1,0,1] if (dx or dy) and (p[0]+dx,p[1]+dy) in nodes] for p in nodes}
 used=set();paths=[]
 for start in sorted(nodes,key=lambda p:(len(adj[p])==2,p)):
  for nxt in adj[start]:
   edge=frozenset((start,nxt))
   if edge in used:continue
   path=[start];previous=start;cur=nxt;used.add(edge)
   while True:
    path.append(cur)
    if len(adj[cur])!=2:break
    options=[p for p in adj[cur] if p!=previous and frozenset((p,cur)) not in used]
    if not options:break
    previous,cur=cur,options[0];used.add(frozenset((previous,cur)))
   line=LineString(path).simplify(.45)
   if line.length>=2 and line.is_simple and not line.is_ring:paths.append(list(line.coords))
 if not paths:rejected+=1;continue
 # Attribute source pixels to their nearest traced branch, without duplicating ownership.
 lines=[LineString(p) for p in paths]
 from shapely.geometry import Point
 allocated=[[] for p in paths]
 for x,y,c in zip(xx,yy,cells):allocated[min(range(len(lines)),key=lambda j:lines[j].distance(Point(int(x),int(y))))].append(int(c))
 for path,assigned in zip(paths,allocated):add('river',path,assigned)
# Fill only derived source-water pixels from nearest dry land; alpha is zero elsewhere.
_,nearest=ndi.distance_transform_edt(~(land&~water),return_indices=True)
clean=np.zeros((h,w,4),np.uint8);clean[:,:,:3]=rgb[nearest[0],nearest[1]];clean[:,:,3]=np.where(suppressed,255,0)
Image.fromarray(clean).save(maps/'hydrology-cleanup.png',optimize=True)
report=dict(schemaVersion=1,dataset=reg['dataset'],width=w,height=h,features=features,limitations=['Candidate extraction, not authoritative hydrological topology.','Subpixel blue ink may remain. Connected river branches are separate editable polylines.','Cleanup is a reversible rendering overlay; terrain, normals and land mask are unchanged.'],stats=dict(lakes=sum(f['type']=='lake' for f in features),rivers=sum(f['type']=='river' for f in features),pixels=int(suppressed.sum()),untracedPixels=int((water&~suppressed).sum()),rejectedComponents=rejected))
(data/'hydrology.json').write_text(json.dumps(report,separators=(',',':')));print(report['stats'])
