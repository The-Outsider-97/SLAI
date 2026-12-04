"""Optional offline GPU QA. pip install moderngl numpy pillow.
Uses EGL software OpenGL; this does not replace a browser WebGL2 test.
"""
import json, math, re
from pathlib import Path
import moderngl
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent.parent;s=(HERE/'src'/'client'/'shader.ts').read_text();v=re.search(r'export const VERTEX = `(.*?)`;',s,re.S).group(1);f=re.search(r'export const FRAGMENT = `(.*?)`;',s,re.S).group(1)
ctx=moderngl.create_standalone_context(backend='egl')
program=ctx.program(vertex_shader=v,fragment_shader=f)
buf=ctx.buffer(np.array([-1,-1,3,-1,-1,3],dtype='f4').tobytes());vao=ctx.simple_vertex_array(program,buf,'position')
for unit,(name,file) in enumerate([('albedoTex','albedo-2048.png'),('normalTex','normal-2048.png'),('heightTex','height-2048.png'),('borderTex','borders-2048.png'),('maskTex','mask-2048.png'),('idTex','ids-continents.png')]):
 im=Image.open((HERE/'data' if file.startswith('ids-') else HERE/'assets'/'maps')/file).convert('RGBA');tex=ctx.texture(im.size,4,im.tobytes());tex.repeat_x=True;tex.repeat_y=False;tex.filter=(moderngl.NEAREST,moderngl.NEAREST) if name=='idTex' else (moderngl.LINEAR,moderngl.LINEAR);tex.use(unit);program[name]=unit
edit=Image.new('RGBA',(2028,1014),(0,0,0,0));from PIL import ImageDraw
draw=ImageDraw.Draw(edit);draw.polygon([(900,400),(1100,400),(1100,600),(900,600)],fill=(255,100,40,180));tex=ctx.texture(edit.size,4,edit.tobytes());tex.repeat_x=True;tex.repeat_y=False;tex.use(6);program['editTex']=6
w,h=1000,760;fb=ctx.simple_framebuffer((w,h));fb.use();ctx.viewport=(0,0,w,h)
def uniform(k,v):
 if k in program:program[k]=v
for k,val in {'editActive':False,'resolution':(w,h),'rotation':0.,'moonRotation':2.7,'time':0.,'mode':0,'selected':0,'hovered':0,'showBorders':True,'showMoon':True,'atmosphere':True,'clouds':False,'tidal':True,'sun':(-8.,-9.,4.),'moon':(3.7*math.cos(-.4),3.7*math.sin(-.4),-.129)}.items():uniform(k,val)
def camera(yaw,pitch,distance):
 eye=np.array([distance*math.cos(pitch)*math.sin(yaw),-distance*math.cos(pitch)*math.cos(yaw),distance*math.sin(pitch)]);forward=-eye/np.linalg.norm(eye);right=np.cross(forward,[0,0,1]);right/=np.linalg.norm(right);up=np.cross(right,forward)
 for k,val in [('eye',eye),('forward',forward),('right',right),('up',up)]:uniform(k,tuple(val))
Path('qa').mkdir(exist_ok=True)
for name,yaw,pitch,distance,mode in [('globe',0,.27,3.65,0),('system',.7,.4,34.,0),('elevation',0,.27,3.65,1),('normal',0,.27,3.65,2)]:
 camera(yaw,pitch,distance);uniform('mode',mode);vao.render(moderngl.TRIANGLES);raw=fb.read(components=3);im=Image.frombytes('RGB',(w,h),raw).transpose(Image.Transpose.FLIP_TOP_BOTTOM);im.save(f'qa/{name}.png');assert np.array(im).std()>5,'Blank render'
camera(0,.27,3.65);uniform('mode',0);uniform('editActive',False);vao.render(moderngl.TRIANGLES);before=np.frombuffer(fb.read(components=3),dtype=np.uint8).astype(int);uniform('editActive',True);vao.render(moderngl.TRIANGLES);raw=fb.read(components=3);after=np.frombuffer(raw,dtype=np.uint8).astype(int);assert np.count_nonzero(abs(after-before)>10)>1000,'Editor overlay not rendered';Image.frombytes('RGB',(w,h),raw).transpose(Image.Transpose.FLIP_TOP_BOTTOM).save('qa/editor-globe.png')
Path('qa/render-verification.json').write_text(json.dumps({'shader':'original GLSL ES 3.00 compiled and linked','backend':ctx.info['GL_RENDERER'],'rendered':['globe','system','elevation','normal','editor-globe'],'editorOverlay':'pixel difference >1000 channels verified','browserWebGL2':'not verified; test browser disables WebGL2'},indent=2));print('PASS: original GLSL ES 3.00 shaders, four offscreen render modes + edited globe overlay')
