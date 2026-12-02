"""Validate identity raster integrity and exact source preservation checks."""
import json
from pathlib import Path
from PIL import Image
import numpy as np
base=Path(__file__).resolve().parent.parent/'data';r=json.loads((base/'geography.json').read_text());features={f['id']:f for f in r['features']};w,h=r['width'],r['height']
assert len(features)==len(r['features'])
assert len({f['key'] for f in features.values()})==len(features)
assert sum(f['type']=='continent' for f in features.values())==4
assert {f['originalName'] for f in features.values() if f['originalName'] and f['type']=='region'}=={'Abiarra','Astaria','Nurqan'}
ocean=next(f['id'] for f in features.values() if f['type']=='ocean')
arrays={}
for layer in ['continents','islands','regions']:
 im=Image.open(base/f'ids-{layer}.png');assert im.size==(w,h)
 a=np.asarray(im,dtype=np.uint32);ids=a[:,:,0]+256*a[:,:,1]+65536*a[:,:,2];arrays[layer]=ids
 assert set(np.unique(ids))<={0,*features}
 for id in np.unique(ids):
  if not id:continue
  f=features[int(id)];x=min(w-1,int(f['anchor'][0]*w));y=min(h-1,int(f['anchor'][1]*h));assert ids[y,x]==id,(layer,id,'anchor not in feature')
assert np.array_equal(arrays['continents']==ocean,arrays['islands']==ocean)
assert np.array_equal(arrays['continents']==ocean,arrays['regions']==ocean)
for layer in ['continents','islands','regions']:assert not np.any((arrays[layer]==ocean)&(arrays['regions']!=ocean))
assert all(f['status']=='candidate' for f in features.values() if f['type']=='region')
report={'result':'passed','features':len(features),'layers':3,'checks':['unique IDs and keys','all anchors inside their ID region','ocean masks identical in every layer','canonical source names retained','four continents','no candidate declared verified']}
Path('qa').mkdir(exist_ok=True);Path('qa/asset-verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
