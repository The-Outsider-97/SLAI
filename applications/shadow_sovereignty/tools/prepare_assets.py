"""Reproducible derivatives; original images are never written to.
Requires Pillow, numpy and scipy only for rebuilding assets, not running the app.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('--output',type=Path,default=Path(__file__).resolve().parent.parent,help='the application folder: textures go to assets/maps, data to data');a=p.parse_args()
src=a.source;out=a.output;maps=out/'assets'/'maps';data=out/'data';maps.mkdir(parents=True,exist_ok=True);data.mkdir(parents=True,exist_ok=True)
names={'albedo':'Clean_Albedo','normal':'Normal_Map','height':'Height_Preview_8bit','borders':'Political_Borders_Overlay','mask':'Land_Ocean_Mask','physical':'Physical_Map'}
hashes={}
for key,n in names.items():
 path=src/f'Shadow_Sovereignty_{n}.png';hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
 im=Image.open(path)
 if key=='borders':
  pixels=np.array(im);red=(pixels[:,:,0]>pixels[:,:,1]*1.3)&(pixels[:,:,0]>pixels[:,:,2]*1.3);pixels[red,3]=0;im=Image.fromarray(pixels)
 for w in [1024,2048,4096]:
  im.resize((w,w//2),Image.Resampling.LANCZOS if key not in ['mask'] else Image.Resampling.NEAREST).save(maps/f'{key}-{w}.png',optimize=True)
# Preserve full-quality surface in compressed RGB; normals/masks stay lossless.
Image.open(src/'Shadow_Sovereignty_Clean_Albedo.png').save(maps/'albedo-8192.jpg',quality=95,subsampling=0)
meta=json.loads((src/'Shadow_Sovereignty_Texture_Metadata.json').read_text());(data/'texture-metadata.json').write_text(json.dumps(meta,indent=2))
w,h=2028,1014
land=np.array(Image.open(src/'Shadow_Sovereignty_Land_Ocean_Mask.png').resize((w,h),Image.Resampling.NEAREST))>127
overlay=np.array(Image.open(src/'Shadow_Sovereignty_Political_Borders_Overlay.png').resize((w,h),Image.Resampling.NEAREST));red=(overlay[:,:,0]>overlay[:,:,1]*1.3)&(overlay[:,:,0]>overlay[:,:,2]*1.3)&(overlay[:,:,3]>20);alpha=overlay[:,:,3].copy();alpha[red]=0
# Closed strokes are candidates, never certified sovereign geometry.
strokes=ndi.binary_closing(alpha>60,iterations=1)
patches,n=ndi.label(land & ~strokes)
landids,nland=ndi.label(land)
areas=np.bincount(landids.ravel());largest=np.argsort(areas[1:])[-4:]+1
# Named continents are assigned using the four largest connected landmasses' locations.
centres={int(i):ndi.center_of_mass(land,landids,int(i)) for i in largest}
north=min(centres,key=lambda i:centres[i][0]);south=max(centres,key=lambda i:centres[i][0]);others=[i for i in centres if i not in [north,south]];west=min(others,key=lambda i:centres[i][1]);east=max(others,key=lambda i:centres[i][1]);cn={north:'Northern Continent',south:'Southern Continent',west:'Western Continent',east:'Eastern Continent'}
features=[];idnext=1

def feature(mask,kind,name='',parent=None,status='derived',key=None):
 global idnext
 ys,xs=np.nonzero(mask)
 cy,cx=float(ys.mean()),float(xs.mean());j=np.argmin((ys-cy)**2+(xs-cx)**2)
 f={'id':idnext,'key':key or f'{kind}-{idnext:04d}','type':kind,'originalName':name,'parent':parent,'status':status,'anchor':[(float(xs[j])+.5)/w,(float(ys[j])+.5)/h],'pixels':int(len(xs))}
 features.append(f);idnext+=1;return f['id']
continent_map=np.zeros((h,w),np.uint32);island_map=np.zeros_like(continent_map);country_map=np.zeros_like(continent_map)
parents={}
for label in sorted(cn,key=lambda i:cn[i]):
 m=landids==label;fid=feature(m,'continent',cn[label],status='derived');continent_map[m]=fid;parents[label]=fid
for label,sl in enumerate(ndi.find_objects(landids),1):
 if sl is None or label in cn: continue
 m=landids[sl]==label
 # No minimum-area cutoff: even one source pixel is retained.
 fid=feature(landids==label,'island',status='unassigned');island_map[sl][m]=fid
for label,sl in enumerate(ndi.find_objects(patches),1):
 if sl is None: continue
 m=patches[sl]==label
 if m.sum()<6: continue # tiny enclosed ink fragments are unknown, not asserted countries
 ls=landids[sl][m];lid=int(np.bincount(ls).argmax());parent=parents.get(lid)
 fid=feature(patches==label,'region',parent=parent,status='candidate');country_map[sl][m]=fid
# Ocean is one connected-world-ocean entity; no invented ocean partitions.
oceanid=feature(~land,'ocean',status='unpartitioned',key='world-ocean');continent_map[~land]=oceanid;island_map[~land]=oceanid;country_map[~land]=oceanid
for name,data in [('continents',continent_map),('islands',island_map),('regions',country_map)]:
 rgb=np.stack([data&255,(data>>8)&255,(data>>16)&255],axis=-1).astype('uint8');Image.fromarray(rgb).save(data/f'ids-{name}.png')
# The three red source labels have known text from the supplied physical atlas.
# Link only the most frequent raster interior beneath each label's ink; keep candidate status.
label_groups,label_n=ndi.label(ndi.binary_dilation(red,iterations=14))
source_labels=[]
for label,sl in enumerate(ndi.find_objects(label_groups),1):
 if sl is None: continue
 ink=(label_groups==label)&red
 if ink.sum()<10: continue
 ys,xs=np.nonzero(ink);cx=float(xs.mean())/w;cy=float(ys.mean())/h
 name='Nurqan' if cy>.6 else 'Abiarra' if cy<.38 else 'Astaria'
 ids=country_map[ink];ids=ids[ids>0]
 if not len(ids): continue
 fid=int(np.bincount(ids).argmax());f=next(x for x in features if x['id']==fid)
 f['originalName']=name;f['sourceLabelAnchor']=[cx,cy];f['nameEvidence']='red text on supplied physical atlas; raster association requires review'
 source_labels.append({'name':name,'feature':f['key'],'inkPixels':int(ink.sum()),'anchor':[cx,cy]})
report={'schemaVersion':1,'dataset':'shadow-sovereignty-source-2028-v2','width':w,'height':h,'features':features,'sourceHashes':hashes,'sourceLabels':source_labels,'limitations':['Raster regions are unverified candidates, not a certified country inventory.','Borders and ambiguous strokes return no region; no nearest-country guessing.','Island sovereignty and separate ocean boundaries are absent.','Continents are derived from four largest connected landmasses; detached islands remain unassigned.','Canonical text is preserved using red label pixels; the associated raster regions still require author verification.'],'extraction':{'alphaThreshold':60,'closingIterations':1,'minimumCandidatePixels':6,'candidateCount':sum(f['type']=='region' for f in features)}}
(data/'geography.json').write_text(json.dumps(report,separators=(',',':')))
print(json.dumps({'features':len(features),'types':{t:sum(f['type']==t for f in features) for t in ['continent','island','region','ocean']},'continents':cn,'source':str(src)},indent=2))
