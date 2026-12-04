/** The globe's GLSL ES 3.00 programs: a full-screen triangle and a ray-cast sphere (planet, moon, sun, atmosphere) sampling the map textures.
 *  The source is the proven shader of the first version of the atlas; the only change is that the edit overlay (``editTex``) now shows the *current*
 *  political map whenever ``editActive`` is set, whether or not the editor is open (see ``globe.ts``). */
export const VERTEX = `#version 300 es
in vec2 position;out vec2 screen;void main(){screen=position;gl_Position=vec4(position,0,1);}`;

export const FRAGMENT = `#version 300 es
precision highp float;
in vec2 screen;out vec4 frag;
uniform vec2 resolution;uniform vec3 eye,right,up,forward,sun,moon;uniform float rotation,moonRotation,time;uniform int mode,selected,hovered;uniform bool showBorders,showMoon,atmosphere,clouds,tidal,editActive;
uniform sampler2D albedoTex,normalTex,heightTex,borderTex,maskTex,idTex,editTex;
const float PI=3.14159265359;
vec3 turn(vec3 p,float a){float c=cos(a),s=sin(a);return vec3(c*p.x-s*p.y,s*p.x+c*p.y,p.z);}
vec2 uv(vec3 p){return vec2(fract(atan(p.y,p.x)/(2.*PI)+.5),clamp(.5-asin(clamp(p.z,-1.,1.))/PI,0.,1.));}
float hit(vec3 o,vec3 d,vec3 c,float r){vec3 q=o-c;float b=dot(q,d),h=b*b-dot(q,q)+r*r;if(h<0.)return -1.;float t=-b-sqrt(h);return t>0.?t:-b+sqrt(h);}
float hash(vec3 p){return fract(sin(dot(p,vec3(127.1,311.7,74.7)))*43758.5453);}
float noise(vec3 p){vec3 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);
float a=mix(hash(i),hash(i+vec3(1,0,0)),f.x);
float b=mix(hash(i+vec3(0,1,0)),hash(i+vec3(1,1,0)),f.x);
float c=mix(hash(i+vec3(0,0,1)),hash(i+vec3(1,0,1)),f.x);
float d=mix(hash(i+vec3(0,1,1)),hash(i+vec3(1,1,1)),f.x);
return mix(mix(a,b,f.y),mix(c,d,f.y),f.z);}
float fbm(vec3 p){return .55*noise(p)+.28*noise(p*2.03)+.12*noise(p*4.1)+.05*noise(p*8.2);}
int fid(vec2 p){ivec3 c=ivec3(round(texture(idTex,p).rgb*255.));return c.x+c.y*256+c.z*65536;}
vec3 surface(vec3 p,vec3 view){vec3 n=normalize(p),q=turn(n,-rotation);vec2 st=uv(q);vec3 base=pow(texture(albedoTex,st).rgb,vec3(2.2));float land=texture(maskTex,st).r;vec3 nm=texture(normalTex,st).rgb*2.-1.;nm.xy*=.33;nm=normalize(nm);vec3 east=normalize(vec3(-q.y,q.x,0.001)),north=normalize(cross(q,east));vec3 detailed=turn(normalize(east*nm.x+north*nm.y+q*nm.z),rotation);vec3 light=normalize(sun-p);float daylight=max(dot(detailed,light),0.);float visibility=1.;if(showMoon&&hit(p+n*.003,light,moon,.273)>0.)visibility=.03;
vec3 col=base*(.018+1.6*daylight*visibility);vec3 halfv=normalize(light+view);float spec=pow(max(dot(detailed,halfv),0.),100.)*.38*(1.-land)*daylight*visibility;col+=vec3(1.,.88,.68)*spec;
if(mode==1){float h=texture(heightTex,st).r;col=mix(vec3(.03,.11,.2),vec3(.9,.86,.63),h)*(.35+.65*daylight);}
if(mode==2)col=texture(normalTex,st).rgb;
if(showBorders&&!editActive){vec4 border=texture(borderTex,st);col=mix(col,vec3(.015,.02,.018),border.a*.85);}
if(clouds&&mode==0){float cloud=smoothstep(.60,.76,fbm(turn(q,time*.0005)*9.));col=mix(col,vec3(.8)*(.08+daylight),cloud*.45);}
if(editActive){vec4 e=texture(editTex,st);col=mix(col,pow(e.rgb,vec3(2.2))*(.22+.78*daylight),e.a);}
int id=fid(st);if(!editActive&&id>0&&(id==selected||id==hovered)){vec2 texel=1./vec2(textureSize(idTex,0));bool edge=fid(st+vec2(texel.x,0))!=id||fid(st-vec2(texel.x,0))!=id||fid(st+vec2(0,texel.y))!=id||fid(st-vec2(0,texel.y))!=id;col=mix(col,vec3(.27,.83,.65),edge?.88:id==selected?.32:.14);}
if(atmosphere&&mode==0){float rim=pow(1.-max(dot(n,view),0.),3.);col+=vec3(.08,.3,.5)*rim*(.1+.7*max(dot(n,light),0.));}return col;}
float moonHeight(vec3 n){float h=fbm(n*7.)*.18;for(int i=0;i<32;i++){float a=float(i);vec3 c=normalize(vec3(hash(vec3(a,1,2)),hash(vec3(a,3,4)),hash(vec3(a,5,6)))*2.-1.);float r=.035+.17*hash(vec3(a,9,0));float d=length(n-c)/r;h-=.13*exp(-d*d*4.);h+=.07*exp(-pow((d-.88)*8.,2.));}return h;}
void main(){vec3 rd=normalize(forward+right*screen.x*(resolution.x/resolution.y)*.41421356+up*screen.y*.41421356);
float t=hit(eye,rd,vec3(0),1.),tm=showMoon?hit(eye,rd,moon,.273):-1.,ts=hit(eye,rd,sun,.7);vec3 col=vec3(.0015,.0025,.005);float star=hash(floor(rd*900.));if(star>.9994)col+=vec3(pow((star-.9994)/.0006,4.))*.42;
if(t>0.)col=surface(eye+rd*t,-rd);
if(tm>0.&&(t<0.||tm<t)){vec3 p=eye+rd*tm,n=normalize(p-moon),q=turn(n,-moonRotation);float h=moonHeight(q);vec3 e=normalize(cross(q,vec3(.01,.01,1))),no=normalize(cross(q,e));float de=(moonHeight(normalize(q+e*.006))-h)/.006,dn=(moonHeight(normalize(q+no*.006))-h)/.006;vec3 nm=turn(normalize(q-e*de*.07-no*dn*.07),moonRotation);vec3 l=normalize(sun-p);float vis=hit(p+n*.001,l,vec3(0),1.)>0.?0.:1.;float maria=smoothstep(.35,.65,fbm(q*3.));col=vec3(.38,.37,.35)*( .55+.45*maria+h)*(.012+1.5*max(dot(nm,l),0.)*vis);}
if(ts>0.&&(t<0.||ts<t)&&(tm<0.||ts<tm)){vec3 n=normalize(eye+rd*ts-sun);float gran=fbm(n*65.+vec3(time*.015,0,0));float limb=.45+.55*pow(max(dot(n,-rd),0.),.5);col=vec3(2.2,1.5,.68)*limb*(.65+.5*gran);}
if(t<0.&&tm<0.){vec3 sd=normalize(sun-eye);float halo=pow(max(dot(rd,sd),0.),600.);col+=vec3(.23,.12,.035)*halo;}
if(atmosphere&&t<0.){float ta=hit(eye,rd,vec3(0),1.045);if(ta>0.&&(tm<0.||ta<tm)){vec3 p=eye+rd*ta;float closest=length(cross(eye,rd));float rim=pow(clamp((1.045-closest)/.045,0.,1.),1.6);col+=vec3(.07,.23,.45)*rim*max(.04,dot(normalize(p),normalize(sun)));}}
col=col/(1.+col*.22);frag=vec4(pow(max(col,vec3(0)),vec3(1./2.2)),1);}`;
