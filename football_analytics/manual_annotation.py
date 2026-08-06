"""Small browser-side annotator for creating YOLO training examples.

The canvas intentionally runs inside Streamlit's component iframe. It does not
modify the source video or the current analysis; it produces an image plus
YOLO/JSON downloads that can be placed in the selected club dataset folder.
"""

from __future__ import annotations

import base64
import io
import json

import numpy as np
from PIL import Image


CLASS_NAMES = ("player", "goalkeeper", "referee", "assistant_referee", "ball")


def _image_data_url(frame_rgb: np.ndarray) -> tuple[str, int, int]:
    image = Image.fromarray(np.asarray(frame_rgb, dtype=np.uint8), mode="RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=92)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}", image.width, image.height


def build_manual_annotation_html(
    frame_rgb: np.ndarray,
    filename_stem: str,
    time_s: float,
) -> str:
    """Return an interactive canvas which downloads YOLO and JSON labels."""

    image_url, width, height = _image_data_url(frame_rgb)
    classes = json.dumps(list(CLASS_NAMES), ensure_ascii=False)
    safe_stem = json.dumps(filename_stem, ensure_ascii=False)
    safe_time = json.dumps(round(float(time_s), 3))
    template = r"""
<!doctype html><html lang="es"><head><meta charset="utf-8"><style>
*{box-sizing:border-box}body{margin:0;background:#0b1118;color:#e5edf5;font:13px system-ui,sans-serif}
.toolbar{display:flex;gap:7px;align-items:center;flex-wrap:wrap;margin-bottom:7px}.toolbar select,.toolbar button{background:#182432;color:#e5edf5;border:1px solid #40556b;border-radius:6px;padding:6px 8px}.toolbar button{cursor:pointer}.toolbar button:hover{background:#24364a}
.canvas-wrap{width:100%;overflow:auto;background:#020509;border:1px solid #33465a;border-radius:7px}.canvas-wrap canvas{display:block;max-width:100%;height:auto;cursor:crosshair}
.help{color:#9caec2;margin:6px 0}.box-list{margin-top:7px;display:flex;gap:5px;flex-wrap:wrap}.tag{background:#182432;border:1px solid #40556b;border-radius:5px;padding:4px 7px}.tag button{margin-left:6px;border:0;background:transparent;color:#fca5a5;cursor:pointer}
</style></head><body>
<div class="toolbar"><label>Clase <select id="className"></select></label><label>Equipo <select id="team"><option>Azul</option><option>Rojo</option><option>Neutro</option></select></label><button id="undo">Deshacer última</button><button id="clear">Limpiar</button><button id="downloadFrame">Descargar imagen</button><button id="downloadLabels">Descargar YOLO .txt</button><button id="downloadJson">Descargar JSON</button></div>
<div class="help">Arrastra sobre cada persona. La clase es lo que aprenderá el detector; el equipo se guarda como metadato y se asigna después por color.</div>
<div class="canvas-wrap"><canvas id="canvas" width="__WIDTH__" height="__HEIGHT__"></canvas></div><div id="boxList" class="box-list"></div>
<script>
const IMAGE='__IMAGE__',W=__WIDTH__,H=__HEIGHT__,CLASSES=__CLASSES__,STEM=__STEM__,TIME=__TIME__;
const canvas=document.getElementById('canvas'),ctx=canvas.getContext('2d'),image=new Image(),boxes=[];let start=null;
const LABELS={player:'Jugador',goalkeeper:'Portero',referee:'Árbitro',assistant_referee:'Linier',ball:'Balón'};
for(const name of CLASSES){const opt=document.createElement('option');opt.value=name;opt.textContent=LABELS[name]||name;document.getElementById('className').appendChild(opt)}
image.onload=()=>{ctx.drawImage(image,0,0,W,H)};image.src=IMAGE;
function point(e){const r=canvas.getBoundingClientRect();return{x:Math.max(0,Math.min(W,(e.clientX-r.left)*W/r.width)),y:Math.max(0,Math.min(H,(e.clientY-r.top)*H/r.height))}}
function render(){ctx.drawImage(image,0,0,W,H);for(const b of boxes){ctx.strokeStyle=b.team==='Azul'?'#2f80ed':b.team==='Rojo'?'#eb5757':'#facc15';ctx.lineWidth=Math.max(2,W/600);ctx.strokeRect(b.x1,b.y1,b.x2-b.x1,b.y2-b.y1);ctx.fillStyle=ctx.strokeStyle;ctx.font='bold 14px system-ui';ctx.fillText((LABELS[b.className]||b.className)+' · '+b.team,b.x1+3,Math.max(15,b.y1-4))}document.getElementById('boxList').innerHTML=boxes.map((b,i)=>`<span class="tag">${i+1}. ${(LABELS[b.className]||b.className)} · ${b.team}<button data-index="${i}">×</button></span>`).join('');document.querySelectorAll('[data-index]').forEach(el=>el.onclick=()=>{boxes.splice(Number(el.dataset.index),1);render()})}
canvas.onpointerdown=e=>{start=point(e);canvas.setPointerCapture(e.pointerId)};canvas.onpointerup=e=>{if(!start)return;const end=point(e),x1=Math.min(start.x,end.x),y1=Math.min(start.y,end.y),x2=Math.max(start.x,end.x),y2=Math.max(start.y,end.y);start=null;if(x2-x1<4||y2-y1<8)return;boxes.push({className:document.getElementById('className').value,team:document.getElementById('team').value,x1,y1,x2,y2});render()};
document.getElementById('undo').onclick=()=>{boxes.pop();render()};document.getElementById('clear').onclick=()=>{boxes.length=0;render()};
function download(name,content,mime){const a=document.createElement('a');a.href=content.startsWith('data:')?content:'data:'+mime+','+encodeURIComponent(content);a.download=name;a.click()}
function labels(){return boxes.map(b=>{const id=CLASSES.indexOf(b.className),cx=((b.x1+b.x2)/2/W).toFixed(6),cy=((b.y1+b.y2)/2/H).toFixed(6),w=((b.x2-b.x1)/W).toFixed(6),h=((b.y2-b.y1)/H).toFixed(6);return `${id} ${cx} ${cy} ${w} ${h}`}).join('\n')+'\n'}
document.getElementById('downloadFrame').onclick=()=>download(STEM+'.jpg',canvas.toDataURL('image/jpeg',.92),'image/jpeg');document.getElementById('downloadLabels').onclick=()=>download(STEM+'.txt',labels(),'text/plain;charset=utf-8');document.getElementById('downloadJson').onclick=()=>download(STEM+'.json',JSON.stringify({image:STEM+'.jpg',time_s:TIME,width:W,height:H,classes:CLASSES,boxes},null,2),'application/json;charset=utf-8');render();
</script></body></html>"""
    return (
        template.replace("__IMAGE__", image_url)
        .replace("__WIDTH__", str(width))
        .replace("__HEIGHT__", str(height))
        .replace("__CLASSES__", classes)
        .replace("__STEM__", safe_stem)
        .replace("__TIME__", safe_time)
    )
