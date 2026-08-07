"""Self-contained 2D tactical player synchronized with the source video."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .corrections import DefensiveLineSelection
from .storage import PROJECT_ROOT, video_fingerprint


STATIC_MEDIA = PROJECT_ROOT / "static" / "media"
INTERACTIVE_FIELDS = [
    "frame", "time_s", "track_id", "internal_id", "team", "role",
    "tactical_role", "tactical_position", "player_name", "shirt_number",
    "slot_number", "x1_px", "y1_px", "x2_px", "y2_px", "x_px", "y_px",
    "x_m", "y_m", "confidence", "coordinate_confidence", "coordinate_valid",
    "coordinate_state", "grass_score", "status", "inferred",
    "team_confidence", "team_samples", "team_source",
]


def prepare_static_video(video_path: str | Path) -> tuple[Path, str]:
    """Expose a browser-compatible MP4 through Streamlit static serving."""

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
            "-map", "0:v:0", "-map", "0:a?", "-c:v", "libx264",
            "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-movflags", "+faststart", str(temporary),
        ]
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        if completed.returncode != 0 or not temporary.is_file():
            temporary.unlink(missing_ok=True)
            detail = completed.stderr.strip().splitlines()[-1] if completed.stderr.strip() else "error desconocido"
            raise RuntimeError(f"No se pudo convertir el vídeo para el navegador: {detail}")
        os.replace(temporary, target)
    return target, f"/app/static/media/{target.name}"


def prepare_static_tracking_data(tracks: pd.DataFrame, cache_token: str) -> tuple[Path, str]:
    """Store precomputed frame data once instead of embedding it in the HTML."""

    STATIC_MEDIA.mkdir(parents=True, exist_ok=True)
    safe_token = "".join(character for character in str(cache_token) if character.isalnum() or character in "-_")[:96]
    target = STATIC_MEDIA / f"tracking_{safe_token or 'analysis'}.js"
    if not target.is_file():
        payload = tracks[[column for column in INTERACTIVE_FIELDS if column in tracks.columns]].copy()
        payload = payload.where(pd.notna(payload), None)
        data = json.dumps(payload.to_dict(orient="records"), ensure_ascii=False, separators=(",", ":"))
        temporary = target.with_suffix(".partial.js")
        temporary.write_text(f"window.FOOTBALL_TRACKS={data};", encoding="utf-8")
        os.replace(temporary, target)
    return target, f"/app/static/media/{target.name}"


def build_interactive_video_html(
    tracks: pd.DataFrame,
    video_url: str,
    fps: float,
    calibrated: bool,
    homography: list[list[float]] | None = None,
    defensive_lines: list[DefensiveLineSelection] | None = None,
    pitch_length_m: float = 105.0,
    pitch_width_m: float = 68.0,
    calibration_quality: float = 0.0,
    attack_blue: str = "+x",
    attack_red: str = "-x",
    halftime_s: float | None = None,
    switch_ends_at_halftime: bool = False,
    data_url: str | None = None,
) -> str:
    """Build the primary interactive video + 2D tactical map.

    The browser only consumes precomputed frame records. It never invokes the
    detector while playing, seeking or selecting a player.
    """

    if data_url:
        data = "[]"
    else:
        payload = tracks[[column for column in INTERACTIVE_FIELDS if column in tracks.columns]].copy()
        payload = payload.where(pd.notna(payload), None)
        data = json.dumps(payload.to_dict(orient="records"), ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    line_payload = json.dumps(
        [asdict(item) for item in (defensive_lines or []) if item.visible],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    template = r'''<!doctype html>
<html lang="es"><head><meta charset="utf-8"><style>
*{box-sizing:border-box}body{margin:0;background:#0b1118;color:#e7eef6;font:14px Inter,system-ui,sans-serif}
.toolbar{display:flex;gap:7px;align-items:center;flex-wrap:wrap;padding:9px;background:#111b26;border:1px solid #25364a;border-radius:10px 10px 0 0}
button,select,label{color:#e7eef6;background:#182635;border:1px solid #385069;border-radius:7px;padding:7px 9px}button{cursor:pointer}label{display:inline-flex;gap:5px;align-items:center}.clock{margin-left:auto;color:#b6c7da;font-variant-numeric:tabular-nums}
.timeline{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:10px;align-items:center;padding:8px 10px;background:#101923;border-inline:1px solid #25364a}.timeline input{width:100%;accent-color:#2f80ed}.status{color:#9fb2c8;font-size:12px}
.layout{display:grid;grid-template-columns:minmax(0,2fr) minmax(330px,1fr);gap:10px;padding:10px;border:1px solid #25364a;border-radius:0 0 10px 10px}.stage{position:relative;min-height:340px;background:#02060a;border-radius:8px;overflow:hidden;display:grid;place-items:center}.stage video{display:block;max-width:100%;width:100%;height:auto;max-height:72vh}.stage canvas{position:absolute;inset:0;width:100%;height:100%;cursor:crosshair}
.side{display:flex;flex-direction:column;gap:10px;min-width:0}.panel{background:#111b26;border:1px solid #2b4056;border-radius:8px;padding:9px}.map-wrap{width:100%;overflow:hidden}.map-wrap canvas{display:block;width:100%;aspect-ratio:var(--pitch-ratio);background:#dcebdc;border-radius:6px;cursor:crosshair}.title{font-weight:750;color:#f6c85f;margin-bottom:5px}.measure{font-size:16px;font-weight:700;color:#f6c85f;min-height:25px}.info{line-height:1.55;min-height:105px;color:#d8e3ef}.hint{font-size:12px;color:#9fb2c8}.badge{padding:3px 7px;border-radius:999px;font-size:12px}.good{background:#123b2a;color:#8fe1b5}.bad{background:#49371a;color:#f7cf7c}
@media(max-width:980px){.layout{grid-template-columns:1fr}.stage video{max-height:none}.side{width:100%}.clock{margin-left:0}}
</style></head><body>
<div class="toolbar">
<button id="back">◀ frame</button><button id="play">▶ Reproducir</button><button id="next">frame ▶</button>
<select id="speed" title="Velocidad"><option value=".5">0,5×</option><option value="1" selected>1×</option><option value="2">2×</option><option value="4">4×</option></select>
<label><input id="boxes" type="checkbox" checked>Cajas</label><label><input id="labels" type="checkbox" checked>Etiquetas</label>
<label><input id="defense" type="checkbox" checked>Línea defensiva</label><label><input id="distances" type="checkbox" checked>Distancias</label><label><input id="showMap" type="checkbox" checked>Mapa 2D</label>
<select id="measureMode" title="Medición"><option value="players">Jugador ↔ jugador</option><option value="goal_left">Jugador ↔ fondo izquierdo</option><option value="goal_right">Jugador ↔ fondo derecho</option><option value="touch_top">Jugador ↔ lateral superior</option><option value="touch_bottom">Jugador ↔ lateral inferior</option><option value="point">Jugador ↔ punto del campo</option></select>
<button id="freeze">Congelar medición</button><button id="clear">Limpiar</button><span class="clock" id="clock">0,00 s</span>
</div>
<div class="timeline"><input id="timeline" type="range" min="0" max="1" step="0.001" value="0"><span class="status" id="status">Preparando…</span></div>
<div class="layout"><div class="stage"><video id="video" preload="metadata" playsinline src="__VIDEO__"></video><canvas id="overlay"></canvas></div>
<aside class="side"><section class="panel map-wrap" id="mapPanel"><canvas id="map" width="840" height="544"></canvas></section>
<section class="panel"><div class="title">Selección y medición</div><div class="measure" id="measure">Selecciona un jugador</div><div class="info" id="info">Pulsa una caja del vídeo o un punto del campo 2D.</div><div class="hint"><span id="calibrationBadge" class="badge"></span> Las posiciones discontinuas son estimaciones breves; después desaparecen.</div></section></aside></div>
__DATA_SCRIPT__<script>
const DATA=window.FOOTBALL_TRACKS||__DATA__,LINES=__LINES__,FPS=__FPS__,CALIBRATED=__CALIBRATED__,QUALITY=__QUALITY__,H=__HOMOGRAPHY__,PL=__PITCH_LENGTH__,PW=__PITCH_WIDTH__,ATTACK={Azul:'__ATTACK_BLUE__',Rojo:'__ATTACK_RED__'},HALFTIME=__HALFTIME__,SWITCH_ENDS=__SWITCH_ENDS__;
const colors={Azul:'#2f80ed',Rojo:'#eb5757','Sin asignar':'#94a3b8','Balón':'#f2c94c'},video=document.getElementById('video'),canvas=document.getElementById('overlay'),ctx=canvas.getContext('2d'),map=document.getElementById('map'),mctx=map.getContext('2d'),timeline=document.getElementById('timeline');
document.documentElement.style.setProperty('--pitch-ratio',`${PL}/${PW}`);let current=[],selected=[],manualPoint=null,frozen=false,frozenRows=[],dragging=false;
const frames=[...new Set(DATA.map(r=>Number(r.frame)))].sort((a,b)=>a-b),byFrame=new Map(frames.map(f=>[f,DATA.filter(r=>Number(r.frame)===f)]));
function finite(v){return v!==null&&v!==''&&Number.isFinite(Number(v))}function key(r){return String(r.internal_id??r.track_id)}
function playerVisible(r){return r.role==='Jugador'&&Number(r.confidence||0)>=.2&&r.status!=='invalid'}
function valid(r){return playerVisible(r)&&r.coordinate_valid!==false&&finite(r.x_m)&&finite(r.y_m)&&Number(r.x_m)>=0&&Number(r.x_m)<=PL&&Number(r.y_m)>=0&&Number(r.y_m)<=PW}
function nearestFrame(t){if(!frames.length)return null;let lo=0,hi=frames.length-1,target=t*FPS;while(lo<hi){const m=(lo+hi)>>1;if(frames[m]<target)lo=m+1;else hi=m}if(lo&&Math.abs(frames[lo-1]-target)<Math.abs(frames[lo]-target))lo--;return frames[lo]}
function videoRect(){const cw=canvas.clientWidth,ch=canvas.clientHeight,vw=video.videoWidth||1,vh=video.videoHeight||1,s=Math.min(cw/vw,ch/vh);return{x:(cw-vw*s)/2,y:(ch-vh*s)/2,s}}
function imagePoint(x,y){const r=videoRect();return{x:r.x+Number(x)*r.s,y:r.y+Number(y)*r.s}}
function resize(){const dpr=devicePixelRatio||1,rect=canvas.getBoundingClientRect();canvas.width=Math.max(1,Math.round(rect.width*dpr));canvas.height=Math.max(1,Math.round(rect.height*dpr));ctx.setTransform(dpr,0,0,dpr,0,0);draw()}
function mx(x){return 12+Number(x)/PL*(map.width-24)}function my(y){return 12+Number(y)/PW*(map.height-24)}
function attackDirection(team,t){let d=ATTACK[team];if(SWITCH_ENDS&&HALFTIME!==null&&t>=HALFTIME)d=d==='+x'?'-x':'+x';return d}
function roleStroke(r){if(r.tactical_role==='Portero'||r.tactical_position==='Portero')return'#f6c85f';if(r.tactical_role==='Defensa')return'#f8fafc';if(r.tactical_role==='Centrocampista')return'#67e8f9';if(r.tactical_role==='Delantero')return'#fb923c';return'#cbd5e1'}
function label(r){if(r.team!=='Azul'&&r.team!=='Rojo')return `Equipo dudoso · ID ${r.internal_id??r.track_id}`;const number=r.slot_number??'?';const position=r.tactical_position&&r.tactical_position!=='Sin asignar'?r.tactical_position:'Sin asignar';return `${number} · ${position}`}
function drawPitch(){mctx.clearRect(0,0,map.width,map.height);mctx.fillStyle='#e3f0e2';mctx.fillRect(0,0,map.width,map.height);mctx.strokeStyle='#345e43';mctx.lineWidth=3;mctx.strokeRect(12,12,map.width-24,map.height-24);mctx.beginPath();mctx.moveTo(map.width/2,12);mctx.lineTo(map.width/2,map.height-12);mctx.stroke();const radius=9.15/PL*(map.width-24);mctx.beginPath();mctx.arc(map.width/2,map.height/2,radius,0,Math.PI*2);mctx.stroke();const pd=16.5/PL*(map.width-24),top=13.84/PW*(map.height-24)+12,bottom=(PW-13.84)/PW*(map.height-24)+12;mctx.strokeRect(12,top,pd,bottom-top);mctx.strokeRect(map.width-12-pd,top,pd,bottom-top);for(const team of ['Azul','Rojo']){const d=attackDirection(team,video.currentTime),x=team==='Azul'?map.width*.34:map.width*.66,y=25;mctx.fillStyle=colors[team];mctx.font='700 13px system-ui';mctx.textAlign='center';mctx.fillText(`${team} ataca ${d==='+x'?'→':'←'}`,x,y)}}
function previousRows(id,frame,maxGap){const rows=DATA.filter(r=>Number(r.internal_id??r.track_id)===Number(id)&&Number(r.frame)<frame&&valid(r)).sort((a,b)=>Number(b.frame)-Number(a.frame));if(!rows.length||frame-Number(rows[0].frame)>maxGap)return null;const last={...rows[0],status:'interpolated',coordinate_state:'estimated'};if(rows.length>1){const delta=Math.max(1,Number(rows[0].frame)-Number(rows[1].frame)),ratio=(frame-Number(rows[0].frame))/delta;for(const c of ['x_m','y_m','x_px','y_px'])if(finite(rows[0][c])&&finite(rows[1][c]))last[c]=Number(rows[0][c])+(Number(rows[0][c])-Number(rows[1][c]))*ratio}if(Number(last.x_m)<0||Number(last.x_m)>PL||Number(last.y_m)<0||Number(last.y_m)>PW)return null;return last}
function defenseGroups(){const f=nearestFrame(video.currentTime),groups=[];for(const line of LINES){const rows=[];for(let i=0;i<line.track_ids.length;i++){const id=Number(line.track_ids[i]);let r=current.find(v=>Number(v.internal_id??v.track_id)===id&&valid(v));if(!r)r=previousRows(id,f,Number(line.max_estimation_frames||6));if(r)rows.push({...r,defensive_label:line.order_labels[i],defensive_order:i})}if(rows.length>=2)groups.push({team:line.team,rows})}return groups}
function drawDefenseVideo(){if(!document.getElementById('defense').checked)return;for(const g of defenseGroups()){ctx.strokeStyle=colors[g.team];ctx.lineWidth=4;for(let i=0;i<g.rows.length-1;i++){const a=g.rows[i],b=g.rows[i+1],pa=imagePoint(a.x_px,a.y_px),pb=imagePoint(b.x_px,b.y_px);ctx.setLineDash(a.status==='interpolated'||b.status==='interpolated'?[8,6]:[]);ctx.beginPath();ctx.moveTo(pa.x,pa.y);ctx.lineTo(pb.x,pb.y);ctx.stroke();if(CALIBRATED&&document.getElementById('distances').checked){const d=Math.hypot(Number(a.x_m)-Number(b.x_m),Number(a.y_m)-Number(b.y_m));ctx.setLineDash([]);ctx.fillStyle='rgba(4,10,15,.8)';ctx.fillRect((pa.x+pb.x)/2-30,(pa.y+pb.y)/2-18,60,20);ctx.fillStyle='#f8fafc';ctx.textAlign='center';ctx.font='700 12px system-ui';ctx.fillText(`${d.toFixed(1)} m`,(pa.x+pb.x)/2,(pa.y+pb.y)/2-4)}}ctx.setLineDash([])}}
function drawVideo(){ctx.clearRect(0,0,canvas.clientWidth,canvas.clientHeight);drawDefenseVideo();const r=videoRect();for(const row of current){if(row.role==='Balón'&&finite(row.x_px)&&finite(row.y_px)){const p=imagePoint(row.x_px,row.y_px);ctx.beginPath();ctx.arc(p.x,p.y,6,0,Math.PI*2);ctx.fillStyle=colors['Balón'];ctx.fill();continue}if(!playerVisible(row)||!finite(row.x1_px))continue;const p=imagePoint(row.x1_px,row.y1_px),w=(Number(row.x2_px)-Number(row.x1_px))*r.s,h=(Number(row.y2_px)-Number(row.y1_px))*r.s,active=selected.includes(key(row)),estimated=row.status==='interpolated';ctx.globalAlpha=estimated?.45:1;ctx.setLineDash(estimated?[6,4]:[]);ctx.strokeStyle=active?'#facc15':(row.team==='Sin asignar'?'#94a3b8':roleStroke(row));ctx.lineWidth=active?4:2;if(document.getElementById('boxes').checked)ctx.strokeRect(p.x,p.y,w,h);if(document.getElementById('labels').checked){const t=label(row),tw=ctx.measureText(t).width+10;ctx.font='600 12px system-ui';ctx.fillStyle='rgba(4,10,15,.82)';ctx.fillRect(p.x,Math.max(0,p.y-21),Math.max(75,tw),19);ctx.fillStyle=colors[row.team]||'#94a3b8';ctx.fillText(t,p.x+5,Math.max(14,p.y-7))}ctx.setLineDash([]);ctx.globalAlpha=1}drawMeasurement(ctx,false)}
function drawDefenseMap(){if(!document.getElementById('defense').checked)return;for(const g of defenseGroups()){for(let i=0;i<g.rows.length-1;i++){const a=g.rows[i],b=g.rows[i+1];mctx.strokeStyle=colors[g.team];mctx.lineWidth=4;mctx.setLineDash(a.status==='interpolated'||b.status==='interpolated'?[8,6]:[]);mctx.beginPath();mctx.moveTo(mx(a.x_m),my(a.y_m));mctx.lineTo(mx(b.x_m),my(b.y_m));mctx.stroke()}mctx.setLineDash([])}}
function drawMap(){drawPitch();drawDefenseMap();for(const row of current){if(row.role==='Balón'&&finite(row.x_m)&&finite(row.y_m)){mctx.beginPath();mctx.arc(mx(row.x_m),my(row.y_m),6,0,Math.PI*2);mctx.fillStyle=colors['Balón'];mctx.fill();continue}if(!valid(row))continue;const active=selected.includes(key(row)),estimated=row.status==='interpolated';mctx.globalAlpha=estimated?.42:1;mctx.setLineDash(estimated?[5,4]:[]);mctx.beginPath();mctx.arc(mx(row.x_m),my(row.y_m),active?11:8,0,Math.PI*2);mctx.fillStyle=colors[row.team]||'#94a3b8';mctx.fill();mctx.strokeStyle=active?'#facc15':roleStroke(row);mctx.lineWidth=active?4:2;mctx.stroke();mctx.setLineDash([]);mctx.fillStyle='#07111c';mctx.font='700 10px system-ui';mctx.textAlign='center';mctx.textBaseline='middle';mctx.fillText(String(row.slot_number??'?'),mx(row.x_m),my(row.y_m));mctx.globalAlpha=1}drawMeasurement(mctx,true)}
function selectedRows(){const rows=frozen?frozenRows:current;return selected.map(k=>rows.find(r=>key(r)===k)).filter(Boolean)}
function measurement(){if(!CALIBRATED)return null;const rows=selectedRows(),mode=document.getElementById('measureMode').value;if(!rows.length)return null;const a=rows[0],pa=[Number(a.x_m),Number(a.y_m)];if(mode==='players')return rows.length<2?null:{a:pa,b:[Number(rows[1].x_m),Number(rows[1].y_m)],label:'jugadores'};if(mode==='goal_left')return{a:pa,b:[0,pa[1]],label:'fondo izquierdo'};if(mode==='goal_right')return{a:pa,b:[PL,pa[1]],label:'fondo derecho'};if(mode==='touch_top')return{a:pa,b:[pa[0],0],label:'lateral superior'};if(mode==='touch_bottom')return{a:pa,b:[pa[0],PW],label:'lateral inferior'};if(mode==='point'&&manualPoint)return{a:pa,b:manualPoint,label:'punto manual'};return null}
function inverse3(m){if(!m)return null;const[a,b,c]=m[0],[d,e,f]=m[1],[g,h,i]=m[2],A=e*i-f*h,B=-(d*i-f*g),C=d*h-e*g,D=-(b*i-c*h),E=a*i-c*g,F=-(a*h-b*g),G=b*f-c*e,Hh=-(a*f-c*d),I=a*e-b*d,det=a*A+b*B+c*C;if(Math.abs(det)<1e-12)return null;return[[A/det,D/det,G/det],[B/det,E/det,Hh/det],[C/det,F/det,I/det]]}const HINV=inverse3(H);
function fieldToImage(p){if(!HINV)return null;const w=HINV[2][0]*p[0]+HINV[2][1]*p[1]+HINV[2][2];return Math.abs(w)<1e-9?null:[(HINV[0][0]*p[0]+HINV[0][1]*p[1]+HINV[0][2])/w,(HINV[1][0]*p[0]+HINV[1][1]*p[1]+HINV[1][2])/w]}
function drawMeasurement(target,onMap){const m=measurement();if(!m)return;let a,b;if(onMap){a={x:mx(m.a[0]),y:my(m.a[1])};b={x:mx(m.b[0]),y:my(m.b[1])}}else{const rows=selectedRows(),ai=rows[0]?[Number(rows[0].x_px),Number(rows[0].y_px)]:null,bi=m.label==='jugadores'&&rows[1]?[Number(rows[1].x_px),Number(rows[1].y_px)]:fieldToImage(m.b);if(!ai||!bi)return;a=imagePoint(ai[0],ai[1]);b=imagePoint(bi[0],bi[1])}target.strokeStyle='#facc15';target.lineWidth=3;target.setLineDash([8,6]);target.beginPath();target.moveTo(a.x,a.y);target.lineTo(b.x,b.y);target.stroke();target.setLineDash([])}
function visibleTime(r){const ids=new Set(DATA.filter(v=>key(v)===key(r)&&v.status==='visible').map(v=>Number(v.frame)));return ids.size*(frames.length>1?Math.max(1,frames[1]-frames[0]):1)/FPS}
function updateInfo(){const rows=selectedRows(),measure=document.getElementById('measure'),info=document.getElementById('info');if(!rows.length){measure.textContent='Selecciona un jugador';info.textContent='Pulsa una caja del vídeo o un punto del campo 2D.';return}const r=rows[0],name=r.player_name?`${r.player_name} · `:'',dorsal=r.shirt_number?` · dorsal ${r.shirt_number}`:'',kit=finite(r.team_confidence)?`${(Number(r.team_confidence)*100).toFixed(0)}%`:'sin datos';info.innerHTML=`${name}${r.team}${dorsal}<br>Equipación ${kit} · ${r.team_source||'sin origen'}<br>Nº táctico ${r.slot_number??'?'} · ${r.tactical_position||'Sin asignar'}<br>ID interno ${r.internal_id??r.track_id} · Track ${r.track_id} · detección ${Number(r.confidence||0).toFixed(2)}<br>Visible ${visibleTime(r).toFixed(1)} s<br>${CALIBRATED?`Campo: ${Number(r.x_m).toFixed(1)} m, ${Number(r.y_m).toFixed(1)} m`:'Coordenadas relativas; calibra para medir'}`;const m=measurement();if(m){const d=Math.hypot(m.a[0]-m.b[0],m.a[1]-m.b[1]);measure.textContent=`Distancia estimada (${m.label}): ${d.toFixed(1)} m${frozen?' · congelada':''}`}else if(!CALIBRATED)measure.textContent='Calibración no válida: distancias desactivadas';else if(document.getElementById('measureMode').value==='players')measure.textContent='Selecciona un segundo jugador';else measure.textContent='Completa la selección'}
function draw(){const f=nearestFrame(video.currentTime);current=f===null?[]:(byFrame.get(f)||[]).filter(r=>playerVisible(r)||r.role==='Balón');document.getElementById('clock').textContent=`${video.currentTime.toFixed(2)} s · ${f===null?'sin datos':'frame '+f}`;if(!dragging)timeline.value=String(video.currentTime||0);drawVideo();drawMap();updateInfo()}
function toggle(r){const k=key(r),mode=document.getElementById('measureMode').value;if(mode==='players')selected=selected.includes(k)?selected.filter(v=>v!==k):(selected.length>=2?[k]:[...selected,k]);else selected=[k];manualPoint=null;draw()}
canvas.onclick=e=>{const rect=canvas.getBoundingClientRect(),vr=videoRect(),x=e.clientX-rect.left,y=e.clientY-rect.top,ix=(x-vr.x)/vr.s,iy=(y-vr.y)/vr.s,hits=current.filter(playerVisible).filter(r=>ix>=Number(r.x1_px)&&ix<=Number(r.x2_px)&&iy>=Number(r.y1_px)&&iy<=Number(r.y2_px)).sort((a,b)=>Number(b.confidence)-Number(a.confidence));if(hits.length)toggle(hits[0])};
map.onclick=e=>{const rect=map.getBoundingClientRect(),x=(e.clientX-rect.left)*map.width/rect.width,y=(e.clientY-rect.top)*map.height/rect.height,hits=current.filter(valid).map(r=>({r,d:Math.hypot(mx(r.x_m)-x,my(r.y_m)-y)})).sort((a,b)=>a.d-b.d);if(hits.length&&hits[0].d<24){toggle(hits[0].r);return}if(document.getElementById('measureMode').value==='point'&&selected.length){manualPoint=[Math.max(0,Math.min(PL,(x-12)/(map.width-24)*PL)),Math.max(0,Math.min(PW,(y-12)/(map.height-24)*PW))];draw()}};
function seek(t){video.pause();video.currentTime=Math.max(0,Math.min(Number.isFinite(video.duration)?video.duration:Number(t),Number(t)));draw()}
document.getElementById('play').onclick=()=>video.paused?video.play().catch(e=>document.getElementById('status').textContent=e.message):video.pause();document.getElementById('back').onclick=()=>seek(video.currentTime-1/FPS);document.getElementById('next').onclick=()=>seek(video.currentTime+1/FPS);document.getElementById('speed').onchange=e=>video.playbackRate=Number(e.target.value);document.getElementById('measureMode').onchange=()=>{selected=[];manualPoint=null;draw()};
for(const id of ['boxes','labels','defense','distances'])document.getElementById(id).onchange=draw;document.getElementById('showMap').onchange=e=>document.getElementById('mapPanel').style.display=e.target.checked?'block':'none';document.getElementById('freeze').onclick=()=>{frozen=!frozen;frozenRows=frozen?current.map(r=>({...r})):[];document.getElementById('freeze').textContent=frozen?'Descongelar medición':'Congelar medición';draw()};document.getElementById('clear').onclick=()=>{selected=[];manualPoint=null;frozen=false;frozenRows=[];document.getElementById('freeze').textContent='Congelar medición';draw()};
timeline.onpointerdown=()=>dragging=true;timeline.oninput=()=>seek(timeline.value);timeline.onchange=()=>{dragging=false;seek(timeline.value)};video.onplay=()=>{document.getElementById('play').textContent='❚❚ Pausar';document.getElementById('status').textContent='Reproduciendo'};video.onpause=()=>{document.getElementById('play').textContent='▶ Reproducir';document.getElementById('status').textContent='Pausado'};video.onloadedmetadata=()=>{timeline.max=String(video.duration||1);document.getElementById('status').textContent='Listo';resize()};video.ontimeupdate=draw;video.onseeked=draw;window.onresize=resize;
const badge=document.getElementById('calibrationBadge');badge.className=`badge ${CALIBRATED?'good':'bad'}`;badge.textContent=CALIBRATED?`Calibración métrica · ${(QUALITY*100).toFixed(0)}%`:'Calibración no métrica';resize();(function loop(){if(!video.paused)draw();requestAnimationFrame(loop)})();
</script></body></html>'''
    replacements = {
        "__DATA__": data,
        "__LINES__": line_payload,
        "__VIDEO__": video_url,
        "__FPS__": str(float(fps)),
        "__CALIBRATED__": "true" if calibrated else "false",
        "__QUALITY__": str(float(calibration_quality)),
        "__HOMOGRAPHY__": json.dumps(homography, ensure_ascii=False) if homography is not None else "null",
        "__PITCH_LENGTH__": str(float(pitch_length_m)),
        "__PITCH_WIDTH__": str(float(pitch_width_m)),
        "__ATTACK_BLUE__": attack_blue,
        "__ATTACK_RED__": attack_red,
        "__HALFTIME__": "null" if halftime_s is None else str(float(halftime_s)),
        "__SWITCH_ENDS__": "true" if switch_ends_at_halftime else "false",
        "__DATA_SCRIPT__": f'<script src="{data_url}"></script>' if data_url else "",
    }
    for marker, value in replacements.items():
        template = template.replace(marker, value)
    return template
