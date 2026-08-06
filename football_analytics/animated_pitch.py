"""Browser-side animated pitch for the Streamlit dashboard."""

from __future__ import annotations

import json

import pandas as pd

from .metrics import build_heatmap


def build_animated_pitch_html(
    tracks: pd.DataFrame,
    fps: float,
    duration_s: float,
    selected_track: int | None = None,
    show_heatmap: bool = False,
    calibrated: bool = False,
) -> str:
    """Build a self-contained play/pause map without Streamlit reruns."""

    fields = ["frame", "time_s", "track_id", "internal_id", "team", "role", "tactical_role", "slot_number", "x_m", "y_m", "confidence", "grass_score", "status", "inferred", "display_label"]
    payload = tracks[[column for column in fields if column in tracks.columns]].copy()
    if "role" not in payload.columns:
        payload["role"] = "Jugador"
    payload = payload.where(pd.notna(payload), None)
    data_json = json.dumps(payload.to_dict(orient="records"), ensure_ascii=False, default=str).replace("</", "<\\/")

    heat_cells: list[dict[str, float]] = []
    if show_heatmap:
        heat_source = tracks
        if "inferred" in heat_source.columns:
            heat_source = heat_source[~heat_source["inferred"].fillna(False)]
        heatmap, x_edges, y_edges = build_heatmap(heat_source, selected_track)
        peak = float(heatmap.max()) if heatmap.size else 0.0
        if peak > 0:
            for y_index in range(heatmap.shape[0]):
                for x_index in range(heatmap.shape[1]):
                    value = float(heatmap[y_index, x_index])
                    if value > 0:
                        heat_cells.append({
                            "x": float(x_edges[x_index]),
                            "y": float(y_edges[y_index]),
                            "w": float(x_edges[x_index + 1] - x_edges[x_index]),
                            "h": float(y_edges[y_index + 1] - y_edges[y_index]),
                            "v": value / peak,
                        })

    template = r"""
<!doctype html>
<html><head><meta charset="utf-8" />
<style>
*{box-sizing:border-box}body{margin:0;font-family:Inter,system-ui,sans-serif;color:#18212b}
.toolbar{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:8px}
button,select{border:1px solid #cbd5e1;background:#fff;border-radius:7px;padding:7px 11px;font-size:14px;cursor:pointer}
button:hover{background:#f1f5f9}input[type=range]{flex:1;min-width:220px;accent-color:#2563eb}
.clock{min-width:112px;font-variant-numeric:tabular-nums;font-size:13px;color:#475569}.count{font-size:13px;color:#475569}
svg{display:block;width:100%;height:600px;max-height:600px;border-radius:10px;background:#f8fafc;border:1px solid #dbe5de}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:13px;margin:7px 2px 0;color:#334155}
.legend span{display:inline-flex;align-items:center;gap:5px}.swatch{width:11px;height:11px;border-radius:50%;display:inline-block;border:1px solid #fff;box-shadow:0 0 0 1px #cbd5e1}
.hint{color:#64748b;font-size:12px;margin-top:6px}.label{font-size:11px;font-weight:700;text-anchor:middle;dominant-baseline:middle;fill:#0f172a;pointer-events:none}
</style></head><body>
<div class="toolbar"><button id="play">▶ Reproducir</button>
<select id="speed"><option value="0.5">0,5×</option><option value="1" selected>1×</option><option value="2">2×</option><option value="4">4×</option></select>
<input id="seek" type="range" min="0" max="__DURATION__" value="0" step="0.05" />
<span id="clock" class="clock">00:00.0 / 00:00.0</span><span id="count" class="count">0 puntos</span><span id="pair" class="clock">Selecciona 2 jugadores</span></div>
<svg id="pitch" viewBox="0 0 1100 700" aria-label="Mapa de posiciones animado">
<rect x="20" y="20" width="1060" height="660" rx="8" fill="#edf4ee"/>
<rect x="90" y="40" width="920" height="600" fill="#e5f2e4" stroke="#143d2a" stroke-width="3"/>
<line x1="550" y1="40" x2="550" y2="640" stroke="#6b8f71" stroke-width="2"/>
<circle cx="550" cy="340" r="80.8" fill="none" stroke="#6b8f71" stroke-width="2"/>
<circle cx="550" cy="340" r="3" fill="#6b8f71"/>
<rect x="90" y="162.1" width="144.6" height="355.8" fill="none" stroke="#6b8f71" stroke-width="2"/>
<rect x="865.4" y="162.1" width="144.6" height="355.8" fill="none" stroke="#6b8f71" stroke-width="2"/>
<rect x="90" y="243.2" width="50.9" height="193.6" fill="none" stroke="#6b8f71" stroke-width="2"/>
<rect x="959.1" y="243.2" width="50.9" height="193.6" fill="none" stroke="#6b8f71" stroke-width="2"/>
<g id="heat"></g><g id="trajectory"></g><g id="tacticalLines"></g><g id="pairLine"></g><g id="points"></g></svg>
<div class="legend"><span><i class="swatch" style="background:#2f80ed"></i>Azul</span><span><i class="swatch" style="background:#eb5757"></i>Rojo</span><span><i class="swatch" style="background:#111827"></i>Árbitro / linier</span><span><i class="swatch" style="background:#f2c94c"></i>Balón</span></div>
<div class="hint">Play, pausa y velocidad funcionan en el navegador sin repetir el análisis Python. Los puntos con baja opacidad son posiciones mantenidas durante una oclusión corta.</div>
<script>
const DATA=__DATA__, HEAT=__HEAT__, FPS=__FPS__, DURATION=__DURATION__, SELECTED=__SELECTED__, CALIBRATED=__CALIBRATED__;
const COLORS={Azul:'#2F80ED',Rojo:'#EB5757','Sin asignar':'#94A3B8',Arbitro:'#111827',Linier:'#111827','Balón':'#F2C94C'};
const frames=[...new Set(DATA.map(r=>Number(r.frame)))].sort((a,b)=>a-b), byFrame=new Map();
for(const row of DATA){const key=Number(row.frame);if(!byFrame.has(key))byFrame.set(key,[]);byFrame.get(key).push(row)}
const points=document.getElementById('points'),heat=document.getElementById('heat'),trajectory=document.getElementById('trajectory'),tacticalLines=document.getElementById('tacticalLines'),pairLine=document.getElementById('pairLine'),seek=document.getElementById('seek'),play=document.getElementById('play'),speed=document.getElementById('speed'),clock=document.getElementById('clock'),count=document.getElementById('count'),pairText=document.getElementById('pair');
let currentTime=frames.length?frames[0]/FPS:0,playing=false,lastStamp=null;
let selectedKeys=[];
function mapX(x){return 90+Number(x)/105*920}function mapY(y){return 640-Number(y)/68*600}
function fmt(s){const m=Math.floor(s/60),sec=(s%60).toFixed(1).padStart(4,'0');return String(m).padStart(2,'0')+':'+sec}
function nearest(target){if(!frames.length)return null;let best=frames[0],dist=Math.abs(best-target);for(const f of frames){const d=Math.abs(f-target);if(d<dist){best=f;dist=d}}return best}
function keyFor(row){if(row.role==='Jugador')return String(row.team)+':player:'+(row.slot_number??row.track_id);if(row.role==='Arbitro')return 'official:referee';if(row.role==='Linier')return 'official:linier:'+(row.slot_number??row.display_label??row.track_id);if(row.role==='Balón')return 'ball';return String(row.role)+':'+String(row.track_id)}
function finiteNumber(v){return Number.isFinite(Number(v))}
function validPlayer(r){const x=Number(r.x_m),y=Number(r.y_m);return r.role==='Jugador'&&(r.team==='Azul'||r.team==='Rojo')&&Number(r.confidence)>=.25&&(!finiteNumber(r.grass_score)||Number(r.grass_score)>=.14)&&finiteNumber(x)&&finiteNumber(y)&&(!CALIBRATED||(x>=0&&x<=105&&y>=0&&y<=68))&&(r.status==='visible'||r.status==='interpolated')}
function rowsAt(target){const f=nearest(target);if(f===null)return[];const rows=(byFrame.get(f)||[]),out=[];for(const team of ['Azul','Rojo'])out.push(...rows.filter(r=>validPlayer(r)&&r.team===team).sort((a,b)=>Number(a.slot_number)-Number(b.slot_number)).slice(0,11));out.push(...rows.filter(r=>r.role==='Arbitro').sort((a,b)=>Number(b.confidence)-Number(a.confidence)).slice(0,1));out.push(...rows.filter(r=>r.role==='Linier').sort((a,b)=>Number(b.confidence)-Number(a.confidence)).slice(0,2));out.push(...rows.filter(r=>r.role==='Balón'&&finiteNumber(r.x_m)&&finiteNumber(r.y_m)).sort((a,b)=>Number(b.confidence)-Number(a.confidence)).slice(0,1));return out}
function drawHeat(){heat.innerHTML='';for(const c of HEAT){const el=document.createElementNS('http://www.w3.org/2000/svg','rect');el.setAttribute('x',mapX(c.x));el.setAttribute('y',mapY(c.y+c.h));el.setAttribute('width',c.w/105*920);el.setAttribute('height',c.h/68*600);el.setAttribute('fill','#f2994a');el.setAttribute('opacity',Math.max(.04,Math.min(.55,c.v*.55)));heat.appendChild(el)}}
function drawTrajectory(){trajectory.innerHTML='';if(SELECTED===null)return;const rows=DATA.filter(r=>Number(r.track_id)===SELECTED&&Number(r.time_s)<=currentTime).sort((a,b)=>Number(a.frame)-Number(b.frame));if(rows.length<2)return;const line=document.createElementNS('http://www.w3.org/2000/svg','polyline');line.setAttribute('points',rows.map(r=>mapX(r.x_m)+','+mapY(r.y_m)).join(' '));line.setAttribute('fill','none');line.setAttribute('stroke','#111827');line.setAttribute('stroke-width','3');line.setAttribute('opacity','.75');trajectory.appendChild(line)}
function drawLines(){tacticalLines.innerHTML='';const rows=rowsAt(currentTime*FPS);for(const team of ['Azul','Rojo'])for(const role of ['Defensa','Centrocampista','Delantero']){const group=rows.filter(r=>r.role==='Jugador'&&r.team===team&&r.tactical_role===role&&!r.held&&Number(r.confidence)>=.25).sort((a,b)=>Number(a.y_m)-Number(b.y_m));if(group.length<2)continue;const line=document.createElementNS('http://www.w3.org/2000/svg','polyline');line.setAttribute('points',group.map(r=>mapX(r.x_m)+','+mapY(r.y_m)).join(' '));line.setAttribute('fill','none');line.setAttribute('stroke',COLORS[team]);line.setAttribute('stroke-width','4');line.setAttribute('opacity','.7');tacticalLines.appendChild(line)}}
function drawPair(){pairLine.innerHTML='';const rows=rowsAt(currentTime*FPS),pairRows=selectedKeys.map(key=>rows.find(row=>keyFor(row)===key)).filter(Boolean);if(pairRows.length<2){pairText.textContent=selectedKeys.length?'Selecciona otro jugador':'Selecciona 2 jugadores';return}if(!CALIBRATED){pairText.textContent='Calibra el campo para medir distancias';return}const a=pairRows[0],b=pairRows[1],line=document.createElementNS('http://www.w3.org/2000/svg','line'),text=document.createElementNS('http://www.w3.org/2000/svg','text'),distance=Math.hypot(Number(a.x_m)-Number(b.x_m),Number(a.y_m)-Number(b.y_m));line.setAttribute('x1',mapX(a.x_m));line.setAttribute('y1',mapY(a.y_m));line.setAttribute('x2',mapX(b.x_m));line.setAttribute('y2',mapY(b.y_m));line.setAttribute('stroke','#111827');line.setAttribute('stroke-width','4');line.setAttribute('stroke-dasharray','8 6');text.setAttribute('x',(mapX(a.x_m)+mapX(b.x_m))/2);text.setAttribute('y',(mapY(a.y_m)+mapY(b.y_m))/2-8);text.setAttribute('text-anchor','middle');text.setAttribute('font-size','13');text.setAttribute('font-weight','700');text.setAttribute('fill','#111827');text.textContent='Distancia estimada: '+distance.toFixed(1)+' m';pairLine.appendChild(line);pairLine.appendChild(text);pairText.textContent='Distancia estimada entre '+(a.display_label||a.team)+' y '+(b.display_label||b.team)+': '+distance.toFixed(1)+' m'}
function drawPoints(){points.innerHTML='';let visibleCount=0;for(const row of rowsAt(currentTime*FPS)){if(SELECTED!==null&&Number(row.track_id)!==SELECTED)continue;const group=document.createElementNS('http://www.w3.org/2000/svg','g'),circle=document.createElementNS('http://www.w3.org/2000/svg','circle'),role=row.role||'Jugador',color=COLORS[row.team]||(role==='Arbitro'||role==='Linier'?COLORS.Arbitro:'#94A3B8'),estimated=Boolean(row.inferred);circle.setAttribute('cx',mapX(row.x_m));circle.setAttribute('cy',mapY(row.y_m));circle.setAttribute('r',role==='Balón'?6:9);circle.setAttribute('fill',color);circle.setAttribute('stroke','#fff');circle.setAttribute('stroke-width','2');circle.setAttribute('opacity',row.held?'.38':estimated?'.24':'1');if(row.held||estimated)circle.setAttribute('stroke-dasharray','3 3');circle.style.cursor=role==='Jugador'?'pointer':'default';circle.addEventListener('click',()=>{if(role!=='Jugador')return;const key=keyFor(row);if(selectedKeys.includes(key))selectedKeys=selectedKeys.filter(item=>item!==key);else selectedKeys=selectedKeys.length>=2?[key]:[...selectedKeys,key];drawPair()});const title=document.createElementNS('http://www.w3.org/2000/svg','title');title.textContent=(row.display_label||role+' · Track #'+row.track_id)+(estimated?' · posición estimada':'');circle.appendChild(title);group.appendChild(circle);if(role!=='Balón'){const label=document.createElementNS('http://www.w3.org/2000/svg','text');label.setAttribute('x',mapX(row.x_m));label.setAttribute('y',mapY(row.y_m));label.setAttribute('class','label');label.textContent=row.display_label||('#'+row.track_id);group.appendChild(label)}points.appendChild(group);visibleCount++}count.textContent=visibleCount+(visibleCount===1?' punto':' puntos')}
function annotateRoleLabels(){const labels=[...document.querySelectorAll('#points text')],rows=rowsAt(currentTime*FPS).filter(r=>r.role!=='BalÃ³n'&&(SELECTED===null||Number(r.track_id)===SELECTED));const short={Portero:'POR',Defensa:'DEF',Centrocampista:'MED',Delantero:'ATA',Desconocido:'?'};labels.forEach((label,index)=>{const row=rows[index];if(row&&row.role==='Jugador')label.textContent=(row.display_label||('#'+row.track_id))+' '+(short[row.tactical_role]||'?')})}
function render(){seek.value=Math.max(0,Math.min(DURATION,currentTime));clock.textContent=fmt(currentTime)+' / '+fmt(DURATION);drawTrajectory();drawLines();drawPoints();annotateRoleLabels();drawPair()}
function tick(stamp){if(lastStamp===null)lastStamp=stamp;if(playing){currentTime+=((stamp-lastStamp)/1000)*Number(speed.value);if(currentTime>=DURATION){currentTime=DURATION;playing=false;play.textContent='▶ Reproducir'}render()}lastStamp=stamp;requestAnimationFrame(tick)}
play.addEventListener('click',()=>{if(!frames.length)return;playing=!playing;lastStamp=null;play.textContent=playing?'❚❚ Pausar':'▶ Reproducir'});seek.addEventListener('input',()=>{currentTime=Number(seek.value);render()});drawHeat();render();requestAnimationFrame(tick);
</script></body></html>
"""
    return (
        template.replace("__DATA__", data_json)
        .replace("__HEAT__", json.dumps(heat_cells, ensure_ascii=False))
        .replace("__FPS__", str(float(fps)))
        .replace("__DURATION__", str(float(max(duration_s, 0.0))))
        .replace("__SELECTED__", "null" if selected_track is None else str(int(selected_track)))
        .replace("__CALIBRATED__", "true" if calibrated else "false")
    )
