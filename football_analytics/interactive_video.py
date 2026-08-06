"""Self-contained browser video player with synchronized tactical Canvas."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pandas as pd

from .storage import PROJECT_ROOT, video_fingerprint


STATIC_MEDIA = PROJECT_ROOT / "static" / "media"


def prepare_static_video(video_path: str | Path) -> tuple[Path, str]:
    """Expose an MP4 through Streamlit static serving, preferring a hard link."""

    source = Path(video_path).resolve()
    STATIC_MEDIA.mkdir(parents=True, exist_ok=True)
    if source.suffix.lower() == ".mp4":
        target = STATIC_MEDIA / f"{video_fingerprint(source)}_{source.name}"
        if target.exists() and target.stat().st_size == source.stat().st_size:
            return target, f"/app/static/media/{target.name}"
        try:
            os.link(source, target)
        except OSError:
            shutil.copy2(source, target)
        return target, f"/app/static/media/{target.name}"

    target = STATIC_MEDIA / f"{video_fingerprint(source)}_{source.stem}.mp4"
    if not target.exists() or target.stat().st_size == 0:
        import imageio_ffmpeg

        temporary = target.with_suffix(".partial.mp4")
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", str(source),
            "-map", "0:v:0", "-map", "0:a?",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart",
            str(temporary),
        ]
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        if completed.returncode != 0 or not temporary.is_file():
            temporary.unlink(missing_ok=True)
            detail = completed.stderr.strip().splitlines()[-1] if completed.stderr.strip() else "error desconocido"
            raise RuntimeError(f"No se pudo convertir el vídeo para el navegador: {detail}")
        os.replace(temporary, target)
    return target, f"/app/static/media/{target.name}"


def build_interactive_video_html(
    tracks: pd.DataFrame,
    video_url: str,
    fps: float,
    calibrated: bool,
    homography: list[list[float]] | None = None,
) -> str:
    fields = [
        "frame", "time_s", "track_id", "internal_id", "team", "role",
        "tactical_role", "slot_number", "x1_px", "y1_px", "x2_px", "y2_px",
        "x_px", "y_px", "x_m", "y_m", "confidence", "grass_score", "status", "inferred",
    ]
    payload = tracks[[column for column in fields if column in tracks.columns]].copy()
    payload = payload.where(pd.notna(payload), None)
    data = json.dumps(payload.to_dict(orient="records"), ensure_ascii=False, separators=(",", ":"))
    template = r"""
<!doctype html><html><head><meta charset="utf-8"><style>
*{box-sizing:border-box}body{margin:0;background:#0b1118;color:#e5edf5;font:14px Inter,system-ui,sans-serif}
.toolbar{display:flex;gap:8px;align-items:center;flex-wrap:wrap;padding:8px;background:#111a24;border-radius:9px 9px 0 0}
button,select,label{color:#e5edf5;background:#182432;border:1px solid #33465a;border-radius:7px;padding:7px 9px}
button{cursor:pointer}label{display:inline-flex;gap:5px;align-items:center;padding:6px 8px}.time{margin-left:auto;font-variant-numeric:tabular-nums;color:#a9bad0}
.timeline-row{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:10px;align-items:center;padding:7px 10px;background:#111a24;border-top:1px solid #243447}
#timeline{width:100%;accent-color:#2f80ed}.player-status{min-width:160px;text-align:right;color:#9caec2;font-size:12px}
.layout{display:grid;grid-template-columns:minmax(0,1.55fr) minmax(260px,.75fr);gap:8px;align-items:start}
.stage{position:relative;background:#020509;min-width:0}.stage video{display:block;width:100%;max-height:72vh;object-fit:contain;background:#000}
.stage canvas{position:absolute;inset:0;width:100%;height:100%;cursor:crosshair;pointer-events:auto}
.side{display:grid;gap:8px}.panel{background:#111a24;border:1px solid #243447;border-radius:9px;padding:10px}
#map{width:100%;aspect-ratio:105/68;display:block;background:#dcebdc;border-radius:6px}
.info{line-height:1.5;min-height:92px}.measure{font-size:16px;font-weight:700;color:#f5c451;min-height:28px}
.hint{font-size:12px;color:#9caec2;margin-top:6px}
@media(max-width:720px){.layout{grid-template-columns:1fr}.stage video{max-height:58vh}.side{grid-template-columns:1fr 1fr}}
@media(max-width:620px){.side{grid-template-columns:1fr}.time{margin-left:0}}
</style></head><body>
<div class="toolbar">
<button id="back">◀ frame</button><button id="play">▶ Reproducir</button><button id="next">frame ▶</button>
<select id="speed"><option value=".5">0,5×</option><option value="1" selected>1×</option><option value="2">2×</option><option value="4">4×</option></select>
<label title="Elige qué quieres medir y después pulsa los jugadores o el mapa.">Modo de medición <select id="measureMode"><option value="players">Jugador ↔ jugador</option><option value="goal_left">Jugador ↔ fondo izquierdo</option><option value="goal_right">Jugador ↔ fondo derecho</option><option value="touch_top">Jugador ↔ lateral superior</option><option value="touch_bottom">Jugador ↔ lateral inferior</option><option value="point">Jugador ↔ punto manual</option><option value="def_mid">Defensa ↔ centro</option><option value="mid_att">Centro ↔ delantera</option></select></label>
<label><input id="boxes" type="checkbox" checked>Cajas</label><label><input id="numbers" type="checkbox" checked>Números</label>
<label><input id="roles" type="checkbox" checked>Roles</label><label><input id="lineDefense" type="checkbox" checked>Defensa</label>
<label><input id="lineMidfield" type="checkbox" checked>Medios</label><label><input id="lineAttack" type="checkbox" checked>Ataque</label>
<label><input id="showMap" type="checkbox" checked>Mapa 2D</label><button id="freeze">Congelar medición</button><button id="clear">Limpiar selección</button>
<span id="clock" class="time">00:00.0</span></div>
<div class="timeline-row"><input id="timeline" type="range" min="0" max="1" step="0.001" value="0" aria-label="Instante del vídeo"><span id="playerStatus" class="player-status">Preparando vídeo…</span></div>
<div class="layout"><div class="stage"><video id="video" preload="auto" playsinline src="__VIDEO__"></video><canvas id="overlay"></canvas></div>
<div class="side"><div class="panel" id="mapPanel"><canvas id="map" width="630" height="408"></canvas></div>
<div class="panel"><div id="measure" class="measure">Selecciona un jugador</div><div id="info" class="info">Pulsa una caja o un punto del mapa.</div>
<div class="hint">La posición usa el contacto con el césped. Solo se dibujan detecciones válidas del instante actual; las estimadas aparecen con trazo discontinuo. Las distancias requieren calibración.</div></div></div></div>
<script>
const DATA=__DATA__,FPS=__FPS__,CALIBRATED=__CALIBRATED__,H=__HOMOGRAPHY__;
const video=document.getElementById('video'),canvas=document.getElementById('overlay'),ctx=canvas.getContext('2d'),map=document.getElementById('map'),mctx=map.getContext('2d'),timeline=document.getElementById('timeline'),playerStatus=document.getElementById('playerStatus');
const frames=[...new Set(DATA.map(r=>Number(r.frame)))].sort((a,b)=>a-b),byFrame=new Map();
for(const r of DATA){const f=Number(r.frame);if(!byFrame.has(f))byFrame.set(f,[]);byFrame.get(f).push(r)}
const colors={Azul:'#2f80ed',Rojo:'#eb5757','Sin asignar':'#94a3b8',Arbitro:'#111827',Linier:'#111827','Balón':'#f2c94c'};
let selected=[],currentRows=[],drawBoxes=true,drawNumbers=true,drawRoles=true,manualPoint=null,frozen=false,frozenRows=[],timelineDragging=false;
const lineVisibility={Defensa:true,Centrocampista:true,Delantero:true};
const frameDiffs=frames.slice(1).map((f,i)=>f-frames[i]).filter(v=>v>0),FRAME_STEP=frameDiffs.length?Math.max(1,Math.min(...frameDiffs)):1;
function nearestFrame(t){const target=t*FPS;if(!frames.length)return null;if(target<frames[0]-FRAME_STEP||target>frames[frames.length-1]+FRAME_STEP)return null;let lo=0,hi=frames.length-1;while(lo<hi){const mid=(lo+hi)>>1;if(frames[mid]<target)lo=mid+1;else hi=mid}const a=frames[lo],b=lo?frames[lo-1]:a;return Math.abs(a-target)<Math.abs(b-target)?a:b}
function resize(){const rect=video.getBoundingClientRect(),dpr=window.devicePixelRatio||1;canvas.width=Math.max(1,Math.round(rect.width*dpr));canvas.height=Math.max(1,Math.round(rect.height*dpr));ctx.setTransform(dpr,0,0,dpr,0,0);draw()}
function videoRect(){const cw=canvas.clientWidth,ch=canvas.clientHeight,vw=video.videoWidth||1,vh=video.videoHeight||1,s=Math.min(cw/vw,ch/vh);return{x:(cw-vw*s)/2,y:(ch-vh*s)/2,s}}
function imagePoint(x,y){const r=videoRect();return{x:r.x+Number(x)*r.s,y:r.y+Number(y)*r.s}}
function roleStroke(r){return r.tactical_role==='Portero'?'#f5c451':r.tactical_role==='Defensa'?'#ffffff':r.tactical_role==='Centrocampista'?'#67e8f9':r.tactical_role==='Delantero'?'#fb923c':'#cbd5e1'}
function finiteNumber(v){return Number.isFinite(Number(v))}
function validPlayer(r){const x=Number(r.x_m),y=Number(r.y_m);return r.role==='Jugador'&&(r.team==='Azul'||r.team==='Rojo')&&Number(r.confidence)>=.25&&(!finiteNumber(r.grass_score)||Number(r.grass_score)>=.14)&&finiteNumber(r.x1_px)&&finiteNumber(r.y1_px)&&finiteNumber(r.x2_px)&&finiteNumber(r.y2_px)&&finiteNumber(x)&&finiteNumber(y)&&(!CALIBRATED||(x>=0&&x<=105&&y>=0&&y<=68))&&(r.status==='visible'||r.status==='interpolated')}
function lineGroups(rows){const out=[];for(const team of ['Azul','Rojo'])for(const role of ['Defensa','Centrocampista','Delantero']){if(!lineVisibility[role])continue;const g=rows.filter(r=>validPlayer(r)&&r.team===team&&r.tactical_role===role).sort((a,b)=>Number(a.y_m)-Number(b.y_m));if(g.length>=2)out.push(g)}return out}
function rowKey(r){return r.team+':'+String(r.slot_number??r.internal_id??r.track_id)}
function drawVideo(){ctx.clearRect(0,0,canvas.clientWidth,canvas.clientHeight);const s=videoRect();
 ctx.lineWidth=3;ctx.globalAlpha=.9;for(const g of lineGroups(currentRows)){ctx.strokeStyle=colors[g[0].team];ctx.beginPath();g.forEach((r,i)=>{const p=imagePoint(r.x_px,r.y_px);i?ctx.lineTo(p.x,p.y):ctx.moveTo(p.x,p.y)});ctx.stroke()}ctx.globalAlpha=1
 for(const r of currentRows){if(r.role==='Balón'&&finiteNumber(r.x_px)&&finiteNumber(r.y_px)){const p=imagePoint(r.x_px,r.y_px);ctx.beginPath();ctx.arc(p.x,p.y,6,0,Math.PI*2);ctx.fillStyle=colors['Balón'];ctx.fill();ctx.strokeStyle='#111827';ctx.lineWidth=2;ctx.stroke();continue}if(!validPlayer(r))continue;const p=imagePoint(r.x1_px,r.y1_px),w=(Number(r.x2_px)-Number(r.x1_px))*s.s,h=(Number(r.y2_px)-Number(r.y1_px))*s.s,c=colors[r.team]||'#94a3b8',active=selected.includes(rowKey(r)),estimated=r.status==='interpolated';ctx.globalAlpha=estimated ? .45 : 1;ctx.setLineDash(estimated?[6,4]:[]);ctx.strokeStyle=active?'#facc15':roleStroke(r);ctx.lineWidth=active?4:2;if(drawBoxes)ctx.strokeRect(p.x,p.y,w,h);if(drawNumbers||drawRoles){const text=(estimated?'~':'')+(drawNumbers?String(r.slot_number??'?'):'')+(drawNumbers&&drawRoles?' · ':'')+(drawRoles?(r.tactical_role||'Desconocido'):'');ctx.font='600 13px system-ui';const tw=ctx.measureText(text).width+10;ctx.fillStyle='rgba(5,10,16,.82)';ctx.fillRect(p.x,Math.max(0,p.y-22),tw,20);ctx.fillStyle=c;ctx.fillText(text,p.x+5,Math.max(14,p.y-7))}ctx.setLineDash([]);ctx.globalAlpha=1}
 drawMeasurementVideo(s)}
function drawPitch(){mctx.clearRect(0,0,map.width,map.height);mctx.fillStyle='#e3f0e2';mctx.fillRect(0,0,map.width,map.height);mctx.strokeStyle='#345e43';mctx.lineWidth=2;mctx.strokeRect(10,10,map.width-20,map.height-20);mctx.beginPath();mctx.moveTo(map.width/2,10);mctx.lineTo(map.width/2,map.height-10);mctx.stroke();mctx.beginPath();mctx.arc(map.width/2,map.height/2,55,0,Math.PI*2);mctx.stroke();mctx.strokeRect(10,83,99,242);mctx.strokeRect(map.width-109,83,99,242)}
function mx(x){return 10+Number(x)/105*(map.width-20)}function my(y){return 10+Number(y)/68*(map.height-20)}
function drawMap(){drawPitch();if(CALIBRATED){for(const g of lineGroups(currentRows)){mctx.strokeStyle=colors[g[0].team];mctx.lineWidth=3;mctx.beginPath();g.forEach((r,i)=>i?mctx.lineTo(mx(r.x_m),my(r.y_m)):mctx.moveTo(mx(r.x_m),my(r.y_m)));mctx.stroke()}}
 for(const r of currentRows){if(r.role==='Balón'&&r.x_m!=null&&r.y_m!=null){mctx.beginPath();mctx.arc(mx(r.x_m),my(r.y_m),6,0,Math.PI*2);mctx.fillStyle=colors['Balón'];mctx.fill();mctx.strokeStyle='#111827';mctx.lineWidth=2;mctx.stroke();continue}if(!validPlayer(r))continue;const active=selected.includes(rowKey(r)),estimated=r.status==='interpolated';mctx.globalAlpha=estimated ? .4 : 1;mctx.setLineDash(estimated?[4,3]:[]);mctx.beginPath();mctx.arc(mx(r.x_m),my(r.y_m),active?10:8,0,Math.PI*2);mctx.fillStyle=colors[r.team];mctx.fill();mctx.strokeStyle=active?'#facc15':roleStroke(r);mctx.lineWidth=active?4:2;mctx.stroke();mctx.setLineDash([]);mctx.fillStyle='#07111c';mctx.font='700 10px system-ui';mctx.textAlign='center';mctx.textBaseline='middle';mctx.fillText(String(r.slot_number??'?'),mx(r.x_m),my(r.y_m));mctx.globalAlpha=1}
 drawMeasurementMap()}
function measurementRows(){return frozen?frozenRows:currentRows}
function selectedRows(){const rows=measurementRows();return selected.map(k=>rows.find(r=>rowKey(r)===k)).filter(Boolean)}
function visibleTime(row){const key=rowKey(row),observed=new Set(DATA.filter(r=>rowKey(r)===key&&r.status!=='interpolated').map(r=>Number(r.frame)));return observed.size*FRAME_STEP/FPS}
function median(values){const v=values.filter(Number.isFinite).sort((a,b)=>a-b);return v.length?v[Math.floor(v.length/2)]:null}
function inverse3(m){if(!m)return null;const a=m[0][0],b=m[0][1],c=m[0][2],d=m[1][0],e=m[1][1],f=m[1][2],g=m[2][0],h=m[2][1],i=m[2][2],A=e*i-f*h,B=-(d*i-f*g),C=d*h-e*g,D=-(b*i-c*h),E=a*i-c*g,F=-(a*h-b*g),G=b*f-c*e,Hh=-(a*f-c*d),I=a*e-b*d,det=a*A+b*B+c*C;if(Math.abs(det)<1e-12)return null;return[[A/det,D/det,G/det],[B/det,E/det,Hh/det],[C/det,F/det,I/det]]}
const HINV=inverse3(H);
function fieldToImage(point){if(!HINV)return null;const x=point[0],y=point[1],w=HINV[2][0]*x+HINV[2][1]*y+HINV[2][2];if(Math.abs(w)<1e-12)return null;return[(HINV[0][0]*x+HINV[0][1]*y+HINV[0][2])/w,(HINV[1][0]*x+HINV[1][1]*y+HINV[1][2])/w]}
function measurement(){if(!CALIBRATED)return null;const rows=selectedRows(),allRows=measurementRows(),mode=document.getElementById('measureMode').value;if(!rows.length)return null;const a=rows[0],pa=[Number(a.x_m),Number(a.y_m)],va=[Number(a.x_px),Number(a.y_px)];if(mode==='players'){if(rows.length<2)return null;const b=rows[1];return{a:pa,b:[Number(b.x_m),Number(b.y_m)],va:va,vb:[Number(b.x_px),Number(b.y_px)],label:'jugadores'}}if(mode==='goal_left')return{a:pa,b:[0,pa[1]],va,label:'línea de fondo izquierda'};if(mode==='goal_right')return{a:pa,b:[105,pa[1]],va,label:'línea de fondo derecha'};if(mode==='touch_top')return{a:pa,b:[pa[0],0],va,label:'línea lateral superior'};if(mode==='touch_bottom')return{a:pa,b:[pa[0],68],va,label:'línea lateral inferior'};if(mode==='point'&&manualPoint)return{a:pa,b:manualPoint,va,label:'punto manual'};if(mode==='def_mid'||mode==='mid_att'){const first=mode==='def_mid'?'Defensa':'Centrocampista',second=mode==='def_mid'?'Centrocampista':'Delantero',team=a.team,g1=allRows.filter(r=>validPlayer(r)&&r.team===team&&r.tactical_role===first),g2=allRows.filter(r=>validPlayer(r)&&r.team===team&&r.tactical_role===second);if(!g1.length||!g2.length)return null;return{a:[median(g1.map(r=>Number(r.x_m))),median(g1.map(r=>Number(r.y_m)))],b:[median(g2.map(r=>Number(r.x_m))),median(g2.map(r=>Number(r.y_m)))],va:[median(g1.map(r=>Number(r.x_px))),median(g1.map(r=>Number(r.y_px)))],vb:[median(g2.map(r=>Number(r.x_px))),median(g2.map(r=>Number(r.y_px)))],label:first+' ↔ '+second}}return null}
function drawMeasurementVideo(s){const m=measurement();if(!m)return;const videoB=m.vb||fieldToImage(m.b);ctx.strokeStyle='#facc15';ctx.lineWidth=3;ctx.setLineDash([8,6]);if(m.va&&videoB){const a=imagePoint(m.va[0],m.va[1]),b=imagePoint(videoB[0],videoB[1]);ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.stroke()}ctx.setLineDash([]);const d=Math.hypot(m.a[0]-m.b[0],m.a[1]-m.b[1]);ctx.fillStyle='rgba(5,10,16,.82)';ctx.fillRect(12,12,280,28);ctx.fillStyle='#facc15';ctx.font='700 15px system-ui';ctx.fillText('Distancia estimada: '+d.toFixed(1)+' m',20,32)}
function drawMeasurementMap(){const m=measurement();if(!m)return;mctx.strokeStyle='#facc15';mctx.lineWidth=3;mctx.setLineDash([7,5]);mctx.beginPath();mctx.moveTo(mx(m.a[0]),my(m.a[1]));mctx.lineTo(mx(m.b[0]),my(m.b[1]));mctx.stroke();mctx.setLineDash([])}
function updateInfo(){const pair=selectedRows(),info=document.getElementById('info'),measure=document.getElementById('measure'),mode=document.getElementById('measureMode').value;if(!pair.length){measure.textContent='Selecciona un jugador';info.textContent='Pulsa una caja o un punto del mapa.';return}const a=pair[0];info.innerHTML=`Equipo: ${a.team}<br>Número táctico: ${a.slot_number??'?'} · Rol: ${a.tactical_role||'Desconocido'}<br>ID interno: ${a.internal_id??a.track_id} · Confianza: ${Number(a.confidence).toFixed(2)}<br>Tiempo visible: ${visibleTime(a).toFixed(1)} s<br>Campo: ${CALIBRATED?Number(a.x_m).toFixed(1)+' m, '+Number(a.y_m).toFixed(1)+' m':'sin coordenadas métricas válidas'}`;if(!CALIBRATED){measure.textContent='Calibra el campo para medir';return}const m=measurement();if(m){const d=Math.hypot(m.a[0]-m.b[0],m.a[1]-m.b[1]);measure.textContent=`Distancia estimada (${m.label}): ${d.toFixed(1)} m${frozen?' · congelada':''}`}else if(mode==='players')measure.textContent='Selecciona un segundo jugador';else if(mode==='point')measure.textContent='Pulsa un punto libre del mapa';else measure.textContent='No hay suficientes jugadores válidos en ambas líneas'}
function draw(){const f=nearestFrame(video.currentTime);currentRows=f==null?[]:(byFrame.get(f)||[]).filter(r=>validPlayer(r)||r.role==='Balón');document.getElementById('clock').textContent=`${video.currentTime.toFixed(2)} s · ${f==null?'sin datos':'frame '+f}`;if(!timelineDragging)timeline.value=String(video.currentTime||0);drawVideo();drawMap();updateInfo()}
function toggleRow(r){const k=rowKey(r),mode=document.getElementById('measureMode').value;if(mode==='players')selected=selected.includes(k)?selected.filter(v=>v!==k):(selected.length>=2?[k]:[...selected,k]);else selected=[k];manualPoint=null;draw()}
canvas.addEventListener('click',e=>{const rect=canvas.getBoundingClientRect(),s=videoRect(),x=e.clientX-rect.left,y=e.clientY-rect.top;if(x<s.x||y<s.y||x>s.x+(video.videoWidth||1)*s.s||y>s.y+(video.videoHeight||1)*s.s)return;const ix=(x-s.x)/s.s,iy=(y-s.y)/s.s;const hits=currentRows.filter(validPlayer).filter(r=>ix>=Number(r.x1_px)&&ix<=Number(r.x2_px)&&iy>=Number(r.y1_px)&&iy<=Number(r.y2_px)).sort((a,b)=>Number(b.confidence)-Number(a.confidence));if(hits.length)toggleRow(hits[0])});
map.addEventListener('click',e=>{const rect=map.getBoundingClientRect(),x=(e.clientX-rect.left)*map.width/rect.width,y=(e.clientY-rect.top)*map.height/rect.height;const hits=currentRows.filter(validPlayer).map(r=>({r,d:Math.hypot(mx(r.x_m)-x,my(r.y_m)-y)})).sort((a,b)=>a.d-b.d);if(hits.length&&hits[0].d<20){toggleRow(hits[0].r);return}if(document.getElementById('measureMode').value==='point'&&selected.length){manualPoint=[Math.max(0,Math.min(105,(x-10)/(map.width-20)*105)),Math.max(0,Math.min(68,(y-10)/(map.height-20)*68))];draw()}});
function seekTo(value){const apply=()=>{video.pause();const limit=Number.isFinite(video.duration)?video.duration:Number(value);video.currentTime=Math.max(0,Math.min(limit,Number(value)));draw()};if(video.readyState>0)apply();else video.addEventListener('loadedmetadata',apply,{once:true})}
document.getElementById('play').onclick=()=>{if(!video.paused){video.pause();return}const request=video.play();if(request)request.catch(error=>{playerStatus.textContent='No se pudo reproducir: '+error.message})};video.onplay=()=>{document.getElementById('play').textContent='❚❚ Pausar';playerStatus.textContent='Reproduciendo'};video.onpause=()=>{document.getElementById('play').textContent='▶ Reproducir';if(video.readyState>0)playerStatus.textContent='Pausado'};
document.getElementById('speed').onchange=e=>video.playbackRate=Number(e.target.value);document.getElementById('measureMode').onchange=()=>{selected=[];manualPoint=null;draw()};document.getElementById('back').onclick=()=>seekTo(video.currentTime-1/FPS);document.getElementById('next').onclick=()=>seekTo(video.currentTime+1/FPS);
timeline.onpointerdown=()=>timelineDragging=true;timeline.oninput=()=>{document.getElementById('clock').textContent=`${Number(timeline.value).toFixed(2)} s`;seekTo(timeline.value)};timeline.onchange=()=>{timelineDragging=false;seekTo(timeline.value)};
document.getElementById('boxes').onchange=e=>{drawBoxes=e.target.checked;draw()};document.getElementById('numbers').onchange=e=>{drawNumbers=e.target.checked;draw()};document.getElementById('roles').onchange=e=>{drawRoles=e.target.checked;draw()};document.getElementById('lineDefense').onchange=e=>{lineVisibility.Defensa=e.target.checked;draw()};document.getElementById('lineMidfield').onchange=e=>{lineVisibility.Centrocampista=e.target.checked;draw()};document.getElementById('lineAttack').onchange=e=>{lineVisibility.Delantero=e.target.checked;draw()};document.getElementById('showMap').onchange=e=>document.getElementById('mapPanel').style.display=e.target.checked?'block':'none';document.getElementById('freeze').onclick=()=>{if(!frozen&&selected.length){frozen=true;frozenRows=currentRows.map(r=>Object.assign({},r));document.getElementById('freeze').textContent='Descongelar medición'}else{frozen=false;frozenRows=[];document.getElementById('freeze').textContent='Congelar medición'}draw()};document.getElementById('clear').onclick=()=>{selected=[];manualPoint=null;frozen=false;frozenRows=[];document.getElementById('freeze').textContent='Congelar medición';draw()};
video.addEventListener('loadedmetadata',()=>{timeline.max=String(video.duration||1);playerStatus.textContent='Listo';resize()});video.addEventListener('canplay',()=>{playerStatus.textContent=video.paused?'Listo':'Reproduciendo'});video.addEventListener('error',()=>{playerStatus.textContent='Error al cargar el vídeo'});video.addEventListener('seeked',draw);video.addEventListener('timeupdate',draw);window.addEventListener('resize',resize);if(video.readyState>0){timeline.max=String(video.duration||1);playerStatus.textContent='Listo'}function loop(){if(!video.paused)draw();requestAnimationFrame(loop)}resize();loop();
</script></body></html>"""
    return (
        template.replace("__DATA__", data)
        .replace("__VIDEO__", video_url)
        .replace("__FPS__", str(float(fps)))
        .replace("__CALIBRATED__", "true" if calibrated else "false")
        .replace("__HOMOGRAPHY__", json.dumps(homography, ensure_ascii=False) if homography is not None else "null")
    )
