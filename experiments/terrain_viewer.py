"""Write an offline WebGL2 viewer using the actual clipped octree triangles."""

import base64
from pathlib import Path
import numpy as np


def write_viewer(tree, path):
    vertices = tree["vertices"].copy()
    center = (vertices.max(0) + vertices.min(0)) / 2
    nodes = tree["nodes"]
    triangles = tree["triangles"]
    owner = np.zeros(len(vertices))
    for k, node in enumerate(nodes):
        start = node["face"]
        owner[triangles[start : start + node["count"]]] = k
    i, j = np.rint(vertices[:, :2].T * 10).astype(int)
    attributes = np.column_stack(
        (vertices - center, owner, tree["fracture"][j, i], tree["resistance"][j, i])
    )

    def encode(a, dtype):
        return base64.b64encode(a.astype(dtype).tobytes()).decode()

    text = HTML.replace("VERTEXDATA", encode(attributes, "<f4")).replace(
        "FACESDATA", encode(triangles, "<u4")
    )
    text = text.replace("NLEAVES", str(sum(nodes["level"] == 0))).replace(
        "METRES", str(round(vertices[:, 0].max(), 1)).replace(".", ",")
    )
    Path(path).write_text(text, encoding="utf8")


HTML = """<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Massif nord · Octree</title>
<style>
body{background:#0b1c28;color:#f2f6ef;margin:0;font:16px system-ui}main{position:absolute;left:4%;top:3%;pointer-events:none}
canvas{display:block;width:100vw;height:100dvh;touch-action:none;cursor:grab}h1{font-size:clamp(23px,3vw,40px);margin:0}
p{color:#a7c7cf;margin:6px 0;font-size:clamp(12px,1.5vw,16px)}nav{display:flex;position:absolute;bottom:4%;left:4%;gap:8px;flex-wrap:wrap}
button{color:white;background:#1a394b;border:1px solid #366276;padding:9px 16px;border-radius:20px;cursor:pointer}
.active{color:#09222c;background:#7de3ca}
</style><canvas></canvas><main><h1>Massif nord · Versant en 3D</h1>
<p>METRES m de côté · Pas de 10 cm · NLEAVES cubes de surface</p><p id="status">Glisser pour tourner · Molette ou boutons pour zoomer</p></main>
<nav><button class="active">Relief</button><button>Octree</button><button>Fractures</button><button>−</button><button>+</button><button>Recentrer</button></nav>
<script>
const canvas=document.querySelector('canvas'),gl=canvas.getContext('webgl2',{antialias:true});
if(!gl){document.querySelector('#status').textContent="Cette vue nécessite WebGL 2.";throw Error('WebGL2')}
const program=gl.createProgram();
function shader(type,src){
 const s=gl.createShader(type);gl.shaderSource(s,src);gl.compileShader(s);
 if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));
 gl.attachShader(program,s)
}
shader(gl.VERTEX_SHADER,`#version 300 es
layout(location=0) in vec3 point;
layout(location=1) in vec3 attr;
uniform vec4 view;
out vec3 p;
out vec3 data;
void main(){
 float a=view.x,b=view.y;
 vec3 right=vec3(cos(a),sin(a),0.);
 vec3 up=vec3(-sin(a)*sin(b),cos(a)*sin(b),cos(b));
 vec3 front=cross(right,up);
 p=point;data=attr;
 gl_Position=vec4(dot(point,right)*min(1.,view.w)*view.z,dot(point,up)*min(1.,1./view.w)*view.z,-dot(point,front)/50.,1.);
}`);
shader(gl.FRAGMENT_SHADER,`#version 300 es
precision highp float;
in vec3 p;
in vec3 data;
uniform int mode;
out vec4 frag;
void main(){
 vec3 n=normalize(cross(dFdx(p),dFdy(p)));
 if(n.z<0.)n=-n;
 float light=.34+.85*max(0.,dot(n,normalize(vec3(.22,.65,.56))));
 vec3 col=mix(vec3(.71,.52,.34),vec3(.69,.73,.68),data.z);
 col*=1.-.45*data.y;
 if(mode==1)col=.58+.3*cos(data.x*2.39+vec3(1.,3.,5.));
 if(mode==2)col=mix(vec3(.16,.42,.48),vec3(1.,.51,.18),data.y);
 frag=vec4(col*light,1.);
}`);
gl.linkProgram(program);
if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));
gl.useProgram(program);
function load(type,s){
 let array=new type(Uint8Array.from(atob(s),c=>c.charCodeAt(0)).buffer);
 let target=type===Float32Array?gl.ARRAY_BUFFER:gl.ELEMENT_ARRAY_BUFFER;
 gl.bindBuffer(target,gl.createBuffer());gl.bufferData(target,array,gl.STATIC_DRAW);return array.length
}
load(Float32Array,'VERTEXDATA');
const count=load(Uint32Array,'FACESDATA');
for(let i=0;i<2;i++){gl.enableVertexAttribArray(i);gl.vertexAttribPointer(i,3,gl.FLOAT,false,24,i*12)}
gl.enable(gl.DEPTH_TEST);gl.clearColor(.043,.11,.157,1);
let a=2.65,b=.59,scale=.043,mode=0;
function draw(){
 gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
 gl.uniform4f(gl.getUniformLocation(program,'view'),a,b,scale,canvas.height/canvas.width);
 gl.uniform1i(gl.getUniformLocation(program,'mode'),mode);
 gl.drawElements(gl.TRIANGLES,count,gl.UNSIGNED_INT,0)
}
function resize(){canvas.width=canvas.clientWidth*devicePixelRatio;canvas.height=canvas.clientHeight*devicePixelRatio;gl.viewport(0,0,canvas.width,canvas.height);draw()}
window.onresize=resize;resize();
let last;
canvas.onpointerdown=e=>{last=e;canvas.setPointerCapture(e.pointerId)};
canvas.onpointermove=e=>{if(last){a-=(e.clientX-last.clientX)*.009;b=Math.min(1.57,Math.max(.05,b+(e.clientY-last.clientY)*.008));last=e;draw()}};
canvas.onlostpointercapture=()=>last=null;
function zoom(f){scale=Math.max(.012,Math.min(.6,scale*f));draw()}
canvas.onwheel=e=>{e.preventDefault();zoom(Math.exp(-e.deltaY*.001))};
const buttons=document.querySelectorAll('button');
buttons.forEach((v,i)=>v.onclick=()=>{
 if(i<3){buttons[mode].classList.remove('active');mode=i;v.classList.add('active')}
 else if(i<5)zoom(i===3?.8:1.25);
 else {a=2.65;b=.59;scale=.043}
 draw()
});
</script></html>"""
