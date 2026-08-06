"""Fútbol 2D — local Streamlit app for coach-oriented video analysis."""

from __future__ import annotations

import json
import hashlib
import os
import base64
from io import BytesIO
from pathlib import Path
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from football_analytics.geometry import PITCH_LENGTH_M, PITCH_WIDTH_M, parse_calibration_correspondences
from football_analytics.animated_pitch import build_animated_pitch_html
from football_analytics.ball_zones import (
    BallZoneInterval,
    build_ball_zone_timeline,
    filter_tracks_by_ball_zone,
    load_ball_intervals,
    save_ball_intervals,
)
from football_analytics.corrections import (
    PlayerCorrection,
    build_role_correction_export,
    load_corrections,
    save_corrections,
)
from football_analytics.club import ensure_club_workspace, team_directory, team_name
from football_analytics.config import CENTRAL_WEIGHTS_DIR, DEFAULT_MODEL_PATH, MIN_PLAYER_GRASS_SCORE
from football_analytics.interactive_video import build_interactive_video_html, prepare_static_video
from football_analytics.manual_annotation import build_manual_annotation_html
from football_analytics.heatmaps import export_heatmap_png, heatmap_matrix, valid_heatmap_positions, visible_time_s
from football_analytics.jobs import RenderJobManager
from football_analytics.logging_config import configure_logging
from football_analytics.metrics import build_heatmap, build_line_snapshot
from football_analytics.measurements import build_quick_measurements
from football_analytics.pipeline import (
    PIPELINE_CACHE_VERSION,
    AnalysisResult,
    analyze_video,
    device_diagnostics,
    resolve_device,
)
from football_analytics.storage import (
    analysis_key,
    ball_intervals_path,
    correction_path,
    export_analysis_bundle,
    load_calibration,
    load_analysis_cache,
    output_directory,
    save_analysis_cache,
    save_calibration,
    video_fingerprint,
)
from football_analytics.tactics import build_tactical_lines

st.set_page_config(page_title="Fútbol 2D", page_icon="⚽", layout="wide")
configure_logging(Path(__file__).resolve().parent)


def discover_model_paths() -> list[Path]:
    """Discover only the central weights catalog used by the Streamlit selector."""

    if not CENTRAL_WEIGHTS_DIR.is_dir():
        return []
    valid_model_name = re.compile(
        r"^(?:BASE_yolo\w+|AUX_yolo\w+|DATASET_v\d+_yolo\w+_(?:best|last))\.pt$",
        flags=re.IGNORECASE,
    )
    return sorted(
        (
            path.resolve()
            for path in CENTRAL_WEIGHTS_DIR.glob("*.pt")
            if path.is_file() and valid_model_name.fullmatch(path.name)
        ),
        key=lambda path: path.name.lower(),
    )


def model_label(path: Path) -> str:
    """Create a label that distinguishes base, auxiliary and dataset versions."""

    name = path.name
    if name.startswith("BASE_"):
        return f"BASE · {name.removeprefix('BASE_')}"
    if name.startswith("AUX_"):
        return f"AUXILIAR · {name.removeprefix('AUX_')}"
    match = re.match(r"DATASET_(v\d+)_yolo11n_(best|last)\.pt$", name, flags=re.IGNORECASE)
    if match:
        version, checkpoint = match.groups()
        return f"{version.upper()} · {checkpoint.upper()} · {name}"
    return f"MODELO · {name}"


def preferred_model_path(models: list[Path]) -> Path | None:
    """Prefer the newest dataset ``best`` checkpoint, then any valid model."""

    dataset_best: list[tuple[int, Path]] = []
    for path in models:
        match = re.fullmatch(
            r"DATASET_v(\d+)_yolo\w+_best\.pt",
            path.name,
            flags=re.IGNORECASE,
        )
        if match:
            dataset_best.append((int(match.group(1)), path))
    if dataset_best:
        return max(dataset_best, key=lambda item: item[0])[1]
    return models[0] if models else None


@st.cache_resource
def render_job_manager() -> RenderJobManager:
    return RenderJobManager()

TEAM_COLORS = {
    "Azul": "#2F80ED",
    "Rojo": "#EB5757",
    "Sin asignar": "#A0AEC0",
    "Arbitro": "#111827",
    "Linier": "#111827",
    "Balón": "#F2C94C",
}


def pitch_figure(
    tracks: pd.DataFrame,
    selected_time: float | None = None,
    selected_track: int | None = None,
    show_heatmap: bool = False,
) -> go.Figure:
    fig = go.Figure()
    visual_tracks = tracks.copy()
    if not visual_tracks.empty:
        visual_tracks = visual_tracks[
            visual_tracks.get("role", pd.Series("Jugador", index=visual_tracks.index)).eq("Jugador")
            & visual_tracks["team"].isin(["Azul", "Rojo"])
            & visual_tracks["confidence"].ge(0.25)
            & visual_tracks["x_m"].between(0, PITCH_LENGTH_M)
            & visual_tracks["y_m"].between(0, PITCH_WIDTH_M)
        ]
        if "grass_score" in visual_tracks:
            visual_tracks = visual_tracks[visual_tracks["grass_score"].ge(MIN_PLAYER_GRASS_SCORE)]
        if "status" in visual_tracks:
            visual_tracks = visual_tracks[visual_tracks["status"].isin(["visible", "interpolated"])]
    if show_heatmap:
        heatmap, x_edges, y_edges = build_heatmap(visual_tracks, selected_track)
        fig.add_trace(
            go.Heatmap(
                x=(x_edges[:-1] + x_edges[1:]) / 2,
                y=(y_edges[:-1] + y_edges[1:]) / 2,
                z=heatmap,
                colorscale=[[0, "rgba(255,255,255,0)"], [0.25, "#BFE3C0"], [1, "#F2994A"]],
                showscale=False,
                hovertemplate="x %{x:.1f} m · y %{y:.1f} m<br>observaciones %{z}<extra></extra>",
            )
        )

    # Pitch outline, halfway line, centre circle and penalty areas.
    shapes = [
        dict(type="rect", x0=0, y0=0, x1=PITCH_LENGTH_M, y1=PITCH_WIDTH_M, line=dict(color="#143D2A", width=3), fillcolor="#E9F5E8", layer="below"),
        dict(type="line", x0=PITCH_LENGTH_M / 2, y0=0, x1=PITCH_LENGTH_M / 2, y1=PITCH_WIDTH_M, line=dict(color="#6B8F71", width=2), layer="below"),
        dict(type="circle", x0=PITCH_LENGTH_M / 2 - 9.15, y0=PITCH_WIDTH_M / 2 - 9.15, x1=PITCH_LENGTH_M / 2 + 9.15, y1=PITCH_WIDTH_M / 2 + 9.15, line=dict(color="#6B8F71", width=2), layer="below"),
        dict(type="rect", x0=0, y0=13.84, x1=16.5, y1=54.16, line=dict(color="#6B8F71", width=2), fillcolor="rgba(0,0,0,0)", layer="below"),
        dict(type="rect", x0=88.5, y0=13.84, x1=105, y1=54.16, line=dict(color="#6B8F71", width=2), fillcolor="rgba(0,0,0,0)", layer="below"),
    ]
    fig.update_layout(shapes=shapes)

    if visual_tracks.empty:
        display = visual_tracks
    elif selected_time is not None:
        source = visual_tracks.assign(time_distance=(visual_tracks["time_s"] - selected_time).abs())
        nearest_frame = source.sort_values("time_distance").iloc[0]["frame"]
        display = visual_tracks[visual_tracks["frame"] == nearest_frame]
    else:
        display = visual_tracks.sort_values("frame").groupby("track_id", as_index=False).tail(1)

    for team, group in display.groupby("team", sort=False):
        fig.add_trace(
            go.Scatter(
                x=group["x_m"], y=group["y_m"], mode="markers+text",
                name=team, text=[f"Nº {int(number)}" if pd.notna(number) else f"Track #{int(track_id)}" for track_id, number in zip(group["track_id"], group.get("slot_number", pd.Series(index=group.index)))], textposition="top center",
                marker=dict(size=12, color=TEAM_COLORS.get(team, "#A0AEC0"), line=dict(color="white", width=1)),
                customdata=np.stack([group["track_id"], group["confidence"]], axis=1),
                hovertemplate="Track %{customdata[0]} · confianza %{customdata[1]:.2f}<br>x %{x:.1f} m · y %{y:.1f} m<extra></extra>",
            )
        )

    if selected_track is not None and not visual_tracks.empty:
        path = visual_tracks[visual_tracks["track_id"] == selected_track].sort_values("frame")
        if not path.empty:
            fig.add_trace(go.Scatter(x=path["x_m"], y=path["y_m"], mode="lines", name=f"Trayectoria #{selected_track}", line=dict(color="#111827", width=3), opacity=0.8))

    fig.update_xaxes(range=[-8, PITCH_LENGTH_M + 8], title="Longitud del campo (m)", fixedrange=True)
    fig.update_yaxes(range=[-8, PITCH_WIDTH_M + 8], title="Anchura del campo (m)", scaleanchor="x", scaleratio=1, fixedrange=True)
    fig.update_layout(height=570, margin=dict(l=20, r=20, t=15, b=20), legend=dict(orientation="h", y=1.06), hovermode="closest")
    return fig


def line_figure(line_metrics: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if line_metrics.empty:
        fig.update_layout(title="Aún no hay suficientes jugadores para estimar líneas")
        return fig
    for team, group in line_metrics.groupby("team"):
        fig.add_trace(go.Scatter(x=group["time_s"], y=group["distance_1_2_m"], mode="lines", name=f"{team} · 1–2", line=dict(color=TEAM_COLORS.get(team, "#A0AEC0"))))
        fig.add_trace(go.Scatter(x=group["time_s"], y=group["distance_2_3_m"], mode="lines", name=f"{team} · 2–3", line=dict(color=TEAM_COLORS.get(team, "#A0AEC0"), dash="dot")))
    fig.update_layout(height=340, margin=dict(l=20, r=20, t=35, b=20), xaxis_title="Tiempo (s)", yaxis_title="Distancia estimada entre líneas (m)", legend=dict(orientation="h", y=1.08))
    return fig


def connected_lines_figure(tracks: pd.DataFrame, selected_time: float, num_lines: int, calibrated: bool = False) -> tuple[go.Figure, pd.DataFrame]:
    """Show the estimated defensive/middle/attacking lines on the pitch."""

    fig = pitch_figure(tracks, selected_time, None, False)
    tactical = build_tactical_lines(tracks, selected_time)
    if not tactical.empty:
        role_numbers = {"Defensa": 1, "Centrocampista": 2, "Delantero": 3}
        snapshot = tactical.rename(columns={"tactical_role": "line_name", "line_depth_m": "line_center_x_m"}).copy()
        snapshot["line_number"] = snapshot["line_name"].map(role_numbers)
    else:
        snapshot = build_line_snapshot(tracks, selected_time, num_lines=num_lines)
    for (team, line_number, line_name), group in snapshot.groupby(["team", "line_number", "line_name"], sort=True):
        group = group.sort_values("y_m")
        fig.add_trace(
            go.Scatter(
                x=group["x_m"],
                y=group["y_m"],
                mode="lines+markers+text",
                name=f"{team} · {line_name}",
                text=[f"#{int(value)}" for value in group["track_id"]],
                textposition="top center",
                line=dict(color=TEAM_COLORS.get(team, "#94A3B8"), width=5, dash="solid" if line_number % 2 else "dot"),
                marker=dict(size=10, color=TEAM_COLORS.get(team, "#94A3B8"), line=dict(color="white", width=1)),
                hovertemplate=f"{team} · {line_name}<br>x %{{x:.1f}} m · y %{{y:.1f}} m<extra></extra>",
            )
        )
    if not snapshot.empty and calibrated:
        centers = snapshot.groupby(["team", "line_number", "line_name"], as_index=False)["line_center_x_m"].first()
        for team, group in centers.groupby("team"):
            ordered = group.sort_values("line_number")
            for previous, current in zip(ordered.iloc[:-1].itertuples(), ordered.iloc[1:].itertuples()):
                midpoint = (previous.line_center_x_m + current.line_center_x_m) / 2
                fig.add_annotation(
                    x=midpoint,
                    y=PITCH_WIDTH_M + 3,
                    text=f"{current.line_center_x_m - previous.line_center_x_m:.1f} m",
                    showarrow=False,
                    font=dict(size=11, color=TEAM_COLORS.get(team, "#334155")),
                )
    fig.update_layout(height=620, title=f"Líneas conectadas · instante {selected_time:.1f} s")
    return fig, snapshot


def save_uploaded_file(uploaded, club_team: str) -> Path:
    """Persist an uploaded video inside the selected club category.

    The content hash prevents a rerun of Streamlit from overwriting a file
    with the same name but different contents.
    """

    upload_dir = team_directory(club_team, "videos")
    original = Path(str(uploaded.name)).name
    suffix = Path(original).suffix.lower() or ".mp4"
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(original).stem).strip("._") or "video"
    payload = bytes(uploaded.getbuffer())
    digest = hashlib.sha256(payload).hexdigest()[:12]
    target = upload_dir / f"{stem}_{digest}{suffix}"
    if not target.is_file():
        target.write_bytes(payload)
    return target


@st.cache_data(show_spinner=False)
def read_video_frame(video_path: str, time_s: float = 0.0) -> np.ndarray:
    import cv2

    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise ValueError(f"No se pudo abrir el vídeo: {video_path}")
    capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(time_s)) * 1000.0)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise ValueError("No se pudo extraer el frame de calibración.")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def role_correction_figure(frame: np.ndarray, rows: pd.DataFrame) -> go.Figure:
    """Build a clickable frame where each detection selects a track."""

    height, width = frame.shape[:2]
    image_buffer = BytesIO()
    Image.fromarray(frame).save(image_buffer, format="JPEG", quality=88)
    image_source = "data:image/jpeg;base64," + base64.b64encode(image_buffer.getvalue()).decode("ascii")
    figure = go.Figure()
    figure.add_layout_image(
        dict(
            source=image_source,
            x=0,
            y=0,
            sizex=width,
            sizey=height,
            xref="x",
            yref="y",
            sizing="stretch",
            layer="below",
        )
    )
    display = rows.copy()
    if "status" in display:
        display = display[display["status"].isin(["visible", "interpolated"])]
    display = display[display["confidence"].ge(0.25)].copy()
    display = display.drop_duplicates("track_id").sort_values("track_id")
    if not display.empty:
        colors = display["team"].map(TEAM_COLORS).fillna("#facc15").tolist()
        customdata = [[int(track_id)] for track_id in display["track_id"]]
        labels = []
        for row in display.itertuples():
            slot = getattr(row, "slot_number", None)
            number = int(slot) if slot is not None and pd.notna(slot) else int(row.track_id)
            labels.append(f"#{number} {getattr(row, 'tactical_role', 'Desconocido')}")
        figure.add_trace(
            go.Scatter(
                x=((display["x1_px"] + display["x2_px"]) / 2.0),
                y=((display["y1_px"] + display["y2_px"]) / 2.0),
                mode="markers+text",
                text=labels,
                textposition="top center",
                customdata=customdata,
                marker=dict(size=24, color="rgba(255,255,255,0.04)", line=dict(color=colors, width=3)),
                hovertemplate="Track %{customdata[0]} · %{text}<extra>Haz clic para corregir</extra>",
                showlegend=False,
            )
        )
        for row, color in zip(display.itertuples(), colors):
            figure.add_shape(
                type="rect",
                x0=float(row.x1_px),
                y0=float(row.y1_px),
                x1=float(row.x2_px),
                y1=float(row.y2_px),
                line=dict(color=color, width=3),
                fillcolor="rgba(0,0,0,0)",
            )
    figure.update_xaxes(range=[0, width], visible=False, fixedrange=True)
    figure.update_yaxes(range=[height, 0], visible=False, fixedrange=True, scaleanchor="x", scaleratio=1)
    figure.update_layout(
        height=560,
        margin=dict(l=0, r=0, t=0, b=0),
        plot_bgcolor="#050a10",
        paper_bgcolor="#050a10",
        hovermode="closest",
        dragmode=False,
    )
    return figure


def selected_track_from_plotly(event: object) -> int | None:
    """Read a track id from Streamlit's Plotly selection event."""

    if event is None:
        return None
    selection = getattr(event, "selection", None)
    if selection is None and isinstance(event, dict):
        selection = event.get("selection")
    if selection is None:
        return None
    points = getattr(selection, "points", None)
    if points is None and isinstance(selection, dict):
        points = selection.get("points", [])
    if not points:
        return None
    point = points[0]
    customdata = getattr(point, "customdata", None)
    if customdata is None and isinstance(point, dict):
        customdata = point.get("customdata")
    if isinstance(customdata, (list, tuple, np.ndarray)):
        customdata = customdata[0] if len(customdata) else None
    try:
        return int(customdata)
    except (TypeError, ValueError):
        return None


def swapped_display_result(result: AnalysisResult, swap_teams: bool) -> AnalysisResult:
    """Return a display-only copy when automatic clusters are reversed."""

    if not swap_teams:
        return result
    mapping = {"Azul": "Rojo", "Rojo": "Azul"}
    tracks = result.tracks.copy()
    summary = result.player_summary.copy()
    lines = result.line_metrics.copy()
    for frame in (tracks, summary, lines):
        if "team" in frame:
            frame["team"] = frame["team"].map(lambda value: mapping.get(value, value))
    return AnalysisResult(
        tracks=tracks,
        player_summary=summary,
        line_metrics=lines,
        fps=result.fps,
        total_frames=result.total_frames,
        width=result.width,
        height=result.height,
        sample_stride=result.sample_stride,
        calibrated=result.calibrated,
        calibration_quality=getattr(result, "calibration_quality", 0.0),
        homography=getattr(result, "homography", None),
        device=getattr(result, "device", "CPU"),
        source_name=result.source_name,
        warnings=result.warnings,
    )


@st.fragment(run_every=1.0)
def render_video_export_panel(result: AnalysisResult, source_path: Path, club_team: str) -> None:
    st.subheader("Vídeo anotado")
    overlay_lines = st.selectbox("Líneas a conectar en el vídeo", [3, 4], index=0, key="overlay_lines")
    include_export_map = st.checkbox("Incluir mini mapa 2D", value=True, key="include_export_map")
    st.caption("El MP4 se genera en segundo plano: la pantalla ya no se oscurece ni queda bloqueada.")
    if st.button("Generar vídeo anotado", type="primary", key="render_annotated_video"):
        if not source_path.is_file():
            st.error("No se encuentra el vídeo fuente. Vuelve a seleccionarlo arriba.")
        else:
            annotated_path = output_directory(
                source_path,
                st.session_state.get("analysis_key"),
                team=club_team,
            ) / f"{source_path.stem}_anotado.mp4"
            job_id = render_job_manager().submit(
                source_path, result.tracks, annotated_path, result.fps, result.sample_stride,
                overlay_lines, result.calibrated, result.total_frames,
                include_export_map,
            )
            st.session_state["render_job_id"] = job_id
            st.session_state["annotated_video_path"] = str(annotated_path)
            st.success(f"Exportación iniciada. El vídeo se guardará en: {annotated_path}")
    job_id = st.session_state.get("render_job_id")
    if not job_id:
        return
    snapshot = render_job_manager().snapshot(job_id)
    if snapshot is None:
        st.warning("No se encuentra el trabajo de exportación.")
        return
    st.progress(snapshot.progress, text=snapshot.message)
    st.code(snapshot.output_path, language="text")
    if snapshot.status == "failed":
        st.error(snapshot.error or "La generación del MP4 ha fallado.")
        return
    if snapshot.status != "completed":
        st.info("La exportación continúa en segundo plano. Puedes seguir usando el resto de la aplicación.")
        return
    saved_video = Path(snapshot.output_path)
    if not saved_video.is_file():
        st.error("El trabajo terminó, pero no se encuentra el archivo de salida.")
        return
    st.success(f"Vídeo guardado en: {saved_video}")
    st.video(str(saved_video))
    cols = st.columns(2)
    if cols[0].button("Abrir carpeta del vídeo", key=f"open_{job_id}"):
        os.startfile(str(saved_video.parent))
    if saved_video.stat().st_size <= 500 * 1024 * 1024:
        cols[1].download_button(
            "Descargar vídeo anotado",
            saved_video.read_bytes(),
            file_name=saved_video.name,
            mime="video/mp4",
            key=f"download_{job_id}",
        )
    else:
        cols[1].caption("Archivo grande: usa la ruta mostrada en lugar de cargarlo de nuevo en el navegador.")


def render_corrections(result: AnalysisResult, source_path: Path, club_team: str) -> None:
    players = result.tracks[result.tracks["role"].eq("Jugador")].copy()
    if players.empty:
        st.info("No hay tracks de jugadores que corregir.")
        return
    path = correction_path(source_path, team=club_team)
    corrections = load_corrections(path)
    ids = sorted(int(value) for value in players["track_id"].unique())
    video_key = video_fingerprint(source_path)
    correction_time = st.slider(
        "Instante para seleccionar una caja",
        min_value=0.0,
        max_value=max(float(result.duration_s), 0.1),
        value=0.0,
        step=max(0.1, 1.0 / max(result.fps, 1.0)),
        key=f"correction_time_{video_key}",
        help="Haz clic sobre una caja del frame. Después asigna equipo, número y rol en el formulario.",
    )
    frame_index = int(players.loc[(players["time_s"] - correction_time).abs().idxmin(), "frame"])
    frame_rows = players[players["frame"].eq(frame_index)]
    try:
        correction_frame = read_video_frame(str(source_path), correction_time)
        selection_event = st.plotly_chart(
            role_correction_figure(correction_frame, frame_rows),
            width="stretch",
            key=f"role_correction_boxes_{video_key}",
            on_select="rerun",
            selection_mode="points",
            config={"displayModeBar": False},
        )
        st.caption("Haz clic en la caja o etiqueta del jugador que quieras corregir. Las cajas muestran el rol actual.")
    except Exception as exc:
        st.warning(f"No se pudo mostrar el frame seleccionable: {exc}")
        selection_event = None
    selected_from_plot = selected_track_from_plotly(selection_event)
    selector_key = f"correction_track_{video_key}"
    if selected_from_plot in ids:
        st.session_state[selector_key] = selected_from_plot
    if selector_key not in st.session_state or st.session_state[selector_key] not in ids:
        st.session_state[selector_key] = ids[0]
    selected = st.selectbox(
        "Track seleccionado",
        ids,
        format_func=lambda value: f"Track #{value}",
        key=selector_key,
    )
    last = players[players["track_id"].eq(selected)].sort_values("frame").iloc[-1]
    existing = corrections.by_track().get(selected)
    teams = ["Azul", "Rojo"]
    roles = ["Portero", "Defensa", "Centrocampista", "Delantero", "Desconocido"]
    with st.form(f"correction_{selected}"):
        team = st.selectbox("Equipo", teams, index=teams.index(existing.team if existing and existing.team else str(last["team"])) if (existing and existing.team or str(last["team"]) in teams) else 0)
        number_default = int(existing.number if existing and existing.number else (last.get("slot_number") or 1))
        number = st.number_input("Número táctico", min_value=1, max_value=11, value=number_default, step=1)
        current_role = existing.tactical_role if existing and existing.tactical_role else str(last.get("tactical_role", "Desconocido"))
        role = st.selectbox("Rol", roles, index=roles.index(current_role) if current_role in roles else 4)
        goalkeeper = st.checkbox(
            "Es portero",
            value=bool(existing.goalkeeper if existing else number_default == 1 or current_role == "Portero"),
            help="Al elegir Portero, el programa utilizará automáticamente el número táctico 1.",
        )
        merge_choices = [0] + [value for value in ids if value != selected]
        merge_into = st.selectbox("Fusionar con otro track (opcional)", merge_choices, format_func=lambda value: "No fusionar" if value == 0 else f"Track #{value}")
        locked = st.checkbox("Bloquear asignación", value=True if existing is None else existing.locked)
        save = st.form_submit_button("Guardar corrección", type="primary")
    if save:
        is_goalkeeper = goalkeeper or role == "Portero"
        replacement = PlayerCorrection(
            track_id=selected,
            team=team,
            number=1 if is_goalkeeper else int(number),
            tactical_role="Portero" if is_goalkeeper else role,
            goalkeeper=is_goalkeeper,
            merge_into=int(merge_into) if merge_into else None,
            locked=locked,
        )
        corrections.players = [item for item in corrections.players if item.track_id != selected] + [replacement]
        try:
            save_corrections(path, corrections)
            st.success(f"Corrección guardada. Vuelve a analizar para aplicarla: {path}")
        except ValueError as exc:
            st.error(str(exc))
    if corrections.players:
        st.dataframe(pd.DataFrame([vars(item) for item in corrections.players]), width="stretch", hide_index=True)
        role_examples = build_role_correction_export(result.tracks, corrections)
        if not role_examples.empty:
            st.download_button(
                "Descargar ejemplos de roles corregidos",
                role_examples.to_csv(index=False).encode("utf-8-sig"),
                file_name="ejemplos_roles_corregidos.csv",
                mime="text/csv",
                help="Exporta las posiciones y roles corregidos para validar o entrenar en el futuro un clasificador táctico separado.",
            )
        st.caption("Estas correcciones se aplican al volver a analizar el vídeo. No cambian las clases YOLO ni reentrenan automáticamente el detector de Roboflow.")


def render_ball_zones(result: AnalysisResult, source_path: Path, club_team: str) -> None:
    path = ball_intervals_path(source_path, team=club_team)
    intervals = load_ball_intervals(path)
    st.write("La detección del balón es secundaria. Si no es fiable, marca intervalos sin inventar una posición.")
    with st.form("ball_interval"):
        columns = st.columns(3)
        start_s = columns[0].number_input("Inicio (s)", min_value=0.0, value=0.0, step=1.0)
        end_s = columns[1].number_input("Final (s)", min_value=0.1, value=min(10.0, max(result.duration_s, 0.1)), step=1.0)
        zone = columns[2].selectbox("Zona", ["Izquierda", "Centro", "Derecha"])
        add = st.form_submit_button("Añadir intervalo")
    if add:
        try:
            intervals.append(BallZoneInterval(float(start_s), float(end_s), zone))
            save_ball_intervals(path, intervals)
            st.success(f"Intervalo guardado: {path}")
        except ValueError as exc:
            st.error(str(exc))
    if intervals and st.button("Eliminar intervalos manuales", key="clear_ball_intervals"):
        save_ball_intervals(path, [])
        intervals = []
        st.success("Intervalos manuales eliminados.")
    timeline = build_ball_zone_timeline(result.tracks, intervals)
    detected = int(timeline["source"].eq("detected").sum()) if not timeline.empty else 0
    manual = int(timeline["source"].eq("manual").sum()) if not timeline.empty else 0
    st.caption(f"Frames con zona detectada: {detected} · zona manual: {manual}")
    st.dataframe(timeline, width="stretch", hide_index=True)
    st.download_button(
        "Descargar zonas_balon.csv",
        timeline.to_csv(index=False).encode("utf-8"),
        file_name="zonas_balon.csv",
        mime="text/csv",
    )


def render_dashboard(result: AnalysisResult, source_path: Path, club_team: str) -> None:
    st.success(f"Análisis terminado: {result.source_name}")
    if result.warnings:
        for warning in result.warnings:
            st.warning(warning)

    metric_cols = st.columns(6)
    players = result.tracks[result.tracks["role"].eq("Jugador")]
    maximum_visible = int(players.groupby(["frame", "team"]).size().max()) if not players.empty else 0
    metric_cols[0].metric("Duración", f"{result.duration_s:.1f} s")
    metric_cols[1].metric("Máx. visibles/equipo", str(maximum_visible))
    metric_cols[2].metric("Observaciones", f"{len(result.tracks):,}")
    metric_cols[3].metric("Calibración", f"Métrica · {getattr(result, 'calibration_quality', 0.0):.0%}" if result.calibrated else "No métrica")
    metric_cols[4].metric("Muestras", f"1/{result.sample_stride}")
    metric_cols[5].metric("Inferencia", getattr(result, "device", "CPU"))

    if result.tracks.empty:
        st.info("No hay datos que visualizar.")
        return

    track_ids = sorted(int(value) for value in players["track_id"].unique())
    time_max = float(result.tracks["time_s"].max())
    controls = st.columns([1, 1])
    player_labels: dict[int, str] = {}
    for track_id, group in players.sort_values("frame").groupby("track_id"):
        first = group.iloc[0]
        team = str(first.get("team", "?"))
        number = first.get("slot_number")
        number_text = f"Nº {int(number)}" if pd.notna(number) else "sin número"
        role = str(first.get("tactical_role", "Desconocido"))
        player_labels[int(track_id)] = f"{team} · {number_text} · {role} · Track #{int(track_id)}"
    player_options: list[object] = ["Todos"] + track_ids
    selected_track_option = controls[0].selectbox(
        "Jugador",
        player_options,
        format_func=lambda value: "Todos los jugadores" if value == "Todos" else player_labels.get(int(value), f"Track #{value}"),
        help="Este selector filtra el mapa, el mapa de calor, la trayectoria y la tabla. Track es el identificador interno; Nº es el número táctico 1–11.",
    )
    selected_track = None if selected_track_option == "Todos" else int(selected_track_option)
    show_heatmap = controls[1].checkbox("Mostrar mapa de calor", value=False)
    display_tracks = result.tracks
    first_time = float(result.tracks["time_s"].min())

    tab_video, tab_map, tab_players, tab_lines, tab_corrections, tab_ball, tab_data = st.tabs(
        ["Vídeo interactivo", "Mapa 2D", "Jugadores", "Líneas tácticas", "Correcciones", "Balón", "Datos / exportación"]
    )
    with tab_video:
        try:
            _, video_url = prepare_static_video(source_path)
            st.iframe(
                build_interactive_video_html(
                    result.tracks,
                    video_url,
                    result.fps,
                    result.calibrated,
                    homography=getattr(result, "homography", None),
                ),
                height=720,
                width="stretch",
            )
        except Exception as exc:
            st.error(f"No se pudo preparar el reproductor interactivo: {exc}")
            st.video(str(source_path))
    with tab_map:
        st.iframe(
            build_animated_pitch_html(
                display_tracks,
                fps=result.fps,
                duration_s=result.duration_s,
                selected_track=selected_track,
                show_heatmap=show_heatmap,
                calibrated=result.calibrated,
            ),
            height=650,
            width="stretch",
        )
        st.caption("Solo aparecen detecciones visibles. Cada equipo utiliza números tácticos únicos del 1 al 11; no se inventan posiciones fuera de plano.")
    with tab_players:
        table = result.player_summary.copy()
        if selected_track is not None:
            table = table[table["track_id"] == selected_track]
        st.dataframe(table, width="stretch", hide_index=True)
        if selected_track is not None:
            st.plotly_chart(pitch_figure(result.tracks, None, selected_track, True), width="stretch")
    with tab_lines:
        line_controls = st.columns([1, 2])
        num_lines = line_controls[0].selectbox("Número de líneas", [3, 4], index=0, help="3 = defensa/medio/ataque. 4 = defensa/medio defensivo/medio ofensivo/ataque.")
        line_time = line_controls[1].slider("Instante para dibujar las líneas", min_value=0.0, max_value=max(time_max, 0.1), value=min(max(first_time, 0.0), max(time_max, 0.1)), step=max(0.1, 1.0 / max(result.fps, 1.0)), key="line_time")
        line_fig, line_snapshot = connected_lines_figure(result.tracks, line_time, num_lines, result.calibrated)
        st.plotly_chart(line_fig, width="stretch")
        if line_snapshot.empty:
            st.info("No hay suficientes jugadores visibles en este instante para construir las líneas.")
        else:
            readable = line_snapshot[["team", "line_number", "line_name", "track_id", "x_m", "y_m", "line_center_x_m"]].copy()
            readable.columns = ["Equipo", "Nº línea", "Nombre", "Track", "x (m)", "y (m)", "Centro de línea x (m)"]
            st.dataframe(readable, width="stretch", hide_index=True)
        if result.calibrated:
            quick = build_quick_measurements(
                result.tracks[
                    (result.tracks["time_s"] - line_time).abs()
                    <= max(result.sample_stride / max(result.fps, 1.0), 0.05)
                ],
                calibrated=True,
            )
            if not quick.empty:
                st.subheader("Mediciones rápidas")
                st.dataframe(
                    quick[["team", "metric", "distance_estimated_m", "method"]],
                    width="stretch",
                    hide_index=True,
                )
        if not result.calibrated:
            st.warning("Las líneas se pueden visualizar, pero las separaciones en metros están desactivadas hasta calibrar el campo.")
        with st.expander("¿Cómo se interpreta?"):
            st.write("Cada color conecta únicamente jugadores del mismo equipo y línea táctica. Las distancias se consideran válidas solo cuando la calibración del campo es métrica.")
        with st.expander("Evolución temporal de las distancias"):
            st.plotly_chart(line_figure(result.line_metrics), width="stretch")
            st.dataframe(result.line_metrics, width="stretch", hide_index=True)
    with tab_corrections:
        render_corrections(result, source_path, club_team)
    with tab_ball:
        render_ball_zones(result, source_path, club_team)
    with tab_data:
        export_files = export_analysis_bundle(
            result,
            source_path,
            st.session_state.get("analysis_key"),
            team=club_team,
        )
        st.info(f"Todos los resultados se guardan en: {next(iter(export_files.values())).parent}")
        st.download_button(
            "Descargar posiciones.csv",
            export_files["positions_csv"].read_bytes(),
            file_name="posiciones.csv",
            mime="text/csv",
        )
        st.download_button(
            "Descargar mediciones.csv",
            export_files["measurements_csv"].read_bytes(),
            file_name="mediciones.csv",
            mime="text/csv",
        )
        st.subheader("Mapa de calor exportable")
        if result.calibrated:
            heat_scope = st.selectbox(
                "Ámbito del mapa de calor",
                ["Jugador seleccionado", "Equipo Azul", "Equipo Rojo", "Rol", "Todos"],
                key="heat_scope",
            )
            heat_role = st.selectbox(
                "Rol",
                ["Portero", "Defensa", "Centrocampista", "Delantero"],
                disabled=heat_scope != "Rol",
                key="heat_role",
            )
            heat_interval = st.slider(
                "Intervalo temporal",
                min_value=0.0,
                max_value=max(result.duration_s, 0.1),
                value=(0.0, max(result.duration_s, 0.1)),
                step=max(0.1, 1.0 / max(result.fps, 1.0)),
                key="heat_interval",
            )
            normalize_heat = st.checkbox("Normalizar por tiempo visible", value=True, key="normalize_heat")
            ball_zone_filter = st.selectbox(
                "Filtrar por zona del balón",
                ["Todas", "Izquierda", "Centro", "Derecha"],
                key="heat_ball_zone",
            )
            if st.button("Generar PNG de mapa de calor", key="export_heatmap"):
                kwargs: dict[str, object] = {"start_s": heat_interval[0], "end_s": heat_interval[1]}
                if heat_scope == "Jugador seleccionado":
                    if selected_track is None:
                        st.error("Selecciona un jugador en el control superior.")
                    else:
                        kwargs["track_id"] = selected_track
                elif heat_scope.startswith("Equipo"):
                    kwargs["team"] = heat_scope.split()[-1]
                elif heat_scope == "Rol":
                    kwargs["tactical_role"] = heat_role
                if heat_scope != "Jugador seleccionado" or selected_track is not None:
                    heat_source = result.tracks
                    if ball_zone_filter != "Todas":
                        timeline = build_ball_zone_timeline(
                            result.tracks,
                            load_ball_intervals(ball_intervals_path(source_path, team=club_team)),
                        )
                        heat_source = filter_tracks_by_ball_zone(result.tracks, timeline, ball_zone_filter)
                    positions = valid_heatmap_positions(heat_source, result.calibrated, **kwargs)
                    heat_dir = next(iter(export_files.values())).parent
                    png_path = export_heatmap_png(
                        positions,
                        heat_dir / "mapa_calor.png",
                        normalize_by_visible_time=normalize_heat,
                    )
                    positions.to_csv(heat_dir / "mapa_calor_datos.csv", index=False, encoding="utf-8-sig")
                    pd.DataFrame(heatmap_matrix(
                        positions,
                        normalize_by_visible_time=normalize_heat,
                    )).to_csv(heat_dir / "mapa_calor_matriz.csv", index=False, encoding="utf-8-sig")
                    st.session_state["heatmap_png"] = str(png_path)
                    st.session_state["heatmap_visible_time_s"] = visible_time_s(positions)
            heat_png = Path(st.session_state.get("heatmap_png", ""))
            if heat_png.is_file():
                st.image(str(heat_png), caption=str(heat_png))
                st.caption(f"Tiempo visible utilizado: {st.session_state.get('heatmap_visible_time_s', 0.0):.1f} s")
                st.download_button("Descargar mapa de calor PNG", heat_png.read_bytes(), heat_png.name, "image/png")
                heat_data = heat_png.parent / "mapa_calor_datos.csv"
                heat_matrix = heat_png.parent / "mapa_calor_matriz.csv"
                heat_downloads = st.columns(2)
                if heat_data.is_file():
                    heat_downloads[0].download_button(
                        "Descargar datos del mapa",
                        heat_data.read_bytes(),
                        heat_data.name,
                        "text/csv",
                    )
                if heat_matrix.is_file():
                    heat_downloads[1].download_button(
                        "Descargar matriz del mapa",
                        heat_matrix.read_bytes(),
                        heat_matrix.name,
                        "text/csv",
                    )
        else:
            st.warning("Calibra el campo para generar un mapa de calor métrico exportable.")
        render_video_export_panel(result, source_path, club_team)
        st.download_button("Descargar resumen.csv", result.player_summary.to_csv(index=False).encode("utf-8"), file_name="resumen_jugadores.csv", mime="text/csv")
        st.download_button("Descargar líneas.csv", result.line_metrics.to_csv(index=False).encode("utf-8"), file_name="distancia_lineas.csv", mime="text/csv")
        st.download_button(
            "Descargar análisis.json",
            export_files["analysis_json"].read_bytes(),
            file_name="analisis_futbol.json",
            mime="application/json",
        )


def main() -> None:
    st.title("⚽ Fútbol 2D")
    st.write(
        "Analiza el vídeo una vez y revisa detecciones, equipos, posiciones, "
        "líneas tácticas, distancias y mapas de calor."
    )
    club_teams = ensure_club_workspace()

    with st.sidebar:
        st.header("Configuración")
        st.caption(
            "Los controles de este panel no ejecutan el modelo. Cambia varios "
            "valores y pulsa **Preparar cambios**; después podrás reanalizar."
        )
        club_team = st.selectbox(
            "Categoría del vídeo",
            [team.slug for team in club_teams],
            index=0,
            format_func=team_name,
            help="Separa vídeos, correcciones y exportaciones por equipo del club.",
        )
        st.caption(f"Vídeos: {team_directory(club_team, 'videos')}")
        with st.expander("Añadir otra categoría", expanded=False):
            with st.form("new_club_team"):
                extra_team = st.text_input(
                    "Nombre de la nueva categoría",
                    placeholder="Ej.: Segundo aficionado",
                )
                create_extra_team = st.form_submit_button("Crear carpeta")
            if create_extra_team:
                try:
                    ensure_club_workspace([extra_team])
                    st.success(f"Categoría creada: {team_name(extra_team)}")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

        discovered_models = discover_model_paths()
        if not discovered_models:
            st.error(f"No hay modelos válidos en: {CENTRAL_WEIGHTS_DIR}")
            st.stop()
        preferred_model = preferred_model_path(discovered_models)
        model_options = [str(path) for path in discovered_models]
        model_labels = {str(path): model_label(path) for path in discovered_models}
        preferred_value = str(preferred_model) if preferred_model else model_options[0]

        with st.form("analysis_configuration", border=True):
            st.subheader("Detección")
            model_path = st.selectbox(
                "Modelo YOLO / Roboflow",
                model_options,
                index=model_options.index(preferred_value)
                if preferred_value in model_options
                else 0,
                format_func=lambda value: model_labels.get(value, value),
                key="model_selector",
                help="La aplicación selecciona por defecto el BEST de la versión de dataset más nueva.",
            )
            confidence = st.slider(
                "Confianza mínima",
                0.05,
                0.80,
                0.25,
                0.05,
                help=(
                    "Probabilidad mínima para aceptar una caja. Menor valor encuentra "
                    "más jugadores lejanos, pero crea más falsos positivos. Empieza en 0,25–0,35."
                ),
            )
            stride = st.slider(
                "Procesar 1 de cada N frames",
                1,
                10,
                2,
                1,
                help=(
                    "N=1 analiza todos los frames y es más preciso/lento. N=2 analiza "
                    "uno de cada dos. Los frames omitidos no ejecutan el modelo."
                ),
            )
            device_choice = st.selectbox(
                "Dispositivo de inferencia",
                ["auto", "cuda", "cpu"],
                index=0,
                help="Auto usa la GPU NVIDIA cuando PyTorch detecta CUDA.",
            )
            max_seconds = st.number_input(
                "Máximo de segundos (0 = vídeo completo)",
                min_value=0.0,
                value=0.0,
                step=10.0,
            )

            st.subheader("Equipaciones")
            use_kit_colours = st.checkbox(
                "Guiar la separación por color",
                value=True,
                help=(
                    "Recomendado. Indica un color representativo de la camiseta de cada "
                    "equipo. Azul/Rojo son nombres de la interfaz, no clases de Roboflow."
                ),
            )
            team_colour_blue = st.color_picker(
                "Equipo A · se mostrará azul",
                value="#F5F5F5",
                help="Ejemplo: si un equipo viste blanco, elige blanco.",
            )
            team_colour_red = st.color_picker(
                "Equipo B · se mostrará rojo",
                value="#23962D",
                help="Ejemplo: si el rival viste verde, elige verde.",
            )
            swap_teams = st.checkbox(
                "Intercambiar nombres visuales Azul / Rojo",
                value=False,
                help="Solo cambia la presentación; no vuelve a detectar.",
            )

            st.subheader("Táctica")
            formation_options = [
                "Automática",
                "4-3-3",
                "4-2-3-1",
                "4-4-2",
                "Manual (correcciones)",
            ]
            formation_blue = st.selectbox("Formación del equipo A", formation_options, index=1)
            formation_red = st.selectbox("Formación del equipo B", formation_options, index=1)
            attack_blue = st.selectbox(
                "Equipo A ataca hacia",
                ["+x", "-x"],
                format_func=lambda value: "Derecha (+x)" if value == "+x" else "Izquierda (-x)",
            )
            attack_red = st.selectbox(
                "Equipo B ataca hacia",
                ["-x", "+x"],
                format_func=lambda value: "Derecha (+x)" if value == "+x" else "Izquierda (-x)",
            )
            switch_ends_at_halftime = st.checkbox(
                "Cambiar porterías tras el descanso",
                value=False,
            )
            halftime_s = st.number_input(
                "Instante del descanso (segundos)",
                min_value=0.0,
                value=2700.0,
                step=60.0,
            )

            st.subheader("Calibración")
            automatic_calibration = st.checkbox(
                "Intentar calibración automática",
                value=False,
                help="Solo se acepta si el terreno completo se reconoce con confianza alta.",
            )
            calibration = st.text_area(
                "Correspondencias manuales (JSON)",
                value="",
                placeholder='{"image_points":[[230,170],[1690,170],[1870,900],[70,900]],'
                '"field_points":[[0,0],[105,0],[105,68],[0,68]]}',
                height=90,
                help="Usa la herramienta guiada de la página si no conoces este formato.",
            )
            config_submitted = st.form_submit_button(
                "Preparar cambios",
                type="primary",
                width="stretch",
            )

        _, device_label = resolve_device(device_choice)
        gpu = device_diagnostics()
        if gpu["cuda_available"]:
            st.success(
                f"{device_label} · {gpu['gpu_name']} · "
                f"{gpu['gpu_memory_gb']} GB · CUDA {gpu['torch_cuda']}"
            )
        else:
            st.error(
                f"PyTorch {gpu['torch_version']} no tiene CUDA activa. "
                "Consulta requirements-cuda.txt."
            )
        if config_submitted:
            st.success("Cambios preparados. El análisis anterior se conserva hasta reanalizar.")

    uploaded = st.file_uploader(
        "Carga un vídeo horizontal",
        type=["mp4", "mov", "avi", "mkv"],
        help="Para partidos grandes es mejor usar la ruta local de abajo.",
    )
    local_path_input = st.text_input(
        "O usa una ruta local (recomendado para vídeos grandes)",
        placeholder=r"C:\Vídeos\partido_01.mp4",
    )
    local_path = Path(local_path_input.strip()).expanduser() if local_path_input.strip() else None
    if uploaded is None and local_path is None:
        st.markdown(
            """
### Flujo recomendado

1. Selecciona el modelo `BEST` más reciente.
2. Indica los dos colores de camiseta del partido.
3. Elige la formación y la dirección de ataque.
4. Carga el vídeo y pulsa **Analizar vídeo**.
5. Corrige equipos, números o roles en la pestaña **Correcciones** y reanaliza una sola vez.
"""
        )
        return

    if uploaded is not None:
        video_path = save_uploaded_file(uploaded, club_team)
        source_name = uploaded.name
        st.info(f"Vídeo guardado para {team_name(club_team)}: {video_path}")
    else:
        video_path = local_path
        if video_path is None or not video_path.exists():
            st.error("La ruta local no existe o no es accesible.")
            return
        source_name = video_path.name
        st.info(
            f"Vídeo local: {video_path} · "
            f"{video_path.stat().st_size / (1024 ** 3):.2f} GB"
        )

    st.session_state["source_video_path"] = str(video_path)
    current_video_fingerprint = video_fingerprint(video_path)
    guided_state_key = f"guided_calibration_{current_video_fingerprint}"

    st.subheader("Herramientas opcionales")
    tool_col1, tool_col2 = st.columns(2)
    open_guided_calibration = tool_col1.toggle(
        "Abrir calibración manual guiada",
        value=False,
        key=f"open_calibration_{current_video_fingerprint}",
        help="Solo hace falta para mostrar distancias estimadas en metros.",
    )
    open_local_annotator = tool_col2.toggle(
        "Abrir anotador local avanzado",
        value=False,
        key=f"open_annotator_{current_video_fingerprint}",
        help="Roboflow Label Assist es la opción recomendada para etiquetar lotes.",
    )

    if open_guided_calibration:
        with st.container(border=True):
            st.markdown(
                """
**Qué hace:** convierte píxeles del vídeo en metros del campo. No detecta jugadores.

1. Busca un segundo donde se vean al menos cuatro cruces o esquinas de líneas.
2. Para cada referencia introduce su posición en la imagen (`x_px`, `y_px`).
3. Indica qué punto real del campo es (`x_campo_m`, `y_campo_m`) sobre 105 × 68 m.
4. Pulsa **Preparar esta calibración** y después **Reanalizar**.
"""
            )
            calibration_time = st.number_input(
                "Segundo del frame de calibración",
                min_value=0.0,
                value=0.0,
                step=1.0,
                key=f"calibration_frame_time_{current_video_fingerprint}",
            )
            try:
                preview = read_video_frame(str(video_path), calibration_time)
                st.image(
                    preview,
                    caption=(
                        f"Frame {calibration_time:.1f} s · "
                        f"resolución {preview.shape[1]}×{preview.shape[0]} píxeles"
                    ),
                )
                default_correspondences = pd.DataFrame([
                    {"referencia": "Punto conocido 1", "x_px": None, "y_px": None, "x_campo_m": 0.0, "y_campo_m": 0.0},
                    {"referencia": "Punto conocido 2", "x_px": None, "y_px": None, "x_campo_m": 105.0, "y_campo_m": 0.0},
                    {"referencia": "Punto conocido 3", "x_px": None, "y_px": None, "x_campo_m": 105.0, "y_campo_m": 68.0},
                    {"referencia": "Punto conocido 4", "x_px": None, "y_px": None, "x_campo_m": 0.0, "y_campo_m": 68.0},
                ])
                edited_points = st.data_editor(
                    default_correspondences,
                    num_rows="dynamic",
                    hide_index=True,
                    key=f"guided_calibration_table_{current_video_fingerprint}",
                )
                if st.button(
                    "Preparar esta calibración",
                    key=f"use_guided_calibration_{current_video_fingerprint}",
                ):
                    numeric = edited_points[
                        ["x_px", "y_px", "x_campo_m", "y_campo_m"]
                    ].apply(pd.to_numeric, errors="coerce").dropna()
                    if len(numeric) < 4:
                        st.error("Completa al menos cuatro referencias válidas.")
                    else:
                        guided_payload = {
                            "image_points": numeric[["x_px", "y_px"]].values.tolist(),
                            "field_points": numeric[["x_campo_m", "y_campo_m"]].values.tolist(),
                        }
                        st.session_state[guided_state_key] = json.dumps(
                            guided_payload,
                            ensure_ascii=False,
                        )
                        st.success("Calibración preparada. Pulsa Reanalizar.")
            except Exception as exc:
                st.error(f"No se pudo abrir el frame: {exc}")

    if open_local_annotator:
        with st.container(border=True):
            st.warning(
                "Esta herramienta exporta una imagen y su TXT YOLO para casos "
                "puntuales. Para decenas o cientos de imágenes usa Roboflow + Label Assist."
            )
            annotation_time = st.number_input(
                "Segundo del frame a etiquetar",
                min_value=0.0,
                max_value=86400.0,
                value=0.0,
                step=1.0,
                key=f"manual_annotation_time_{current_video_fingerprint}",
            )
            try:
                annotation_frame = read_video_frame(str(video_path), annotation_time)
                annotation_stem = (
                    f"{Path(source_name).stem}_{int(round(annotation_time * 1000)):09d}ms"
                )
                st.iframe(
                    build_manual_annotation_html(
                        annotation_frame,
                        annotation_stem,
                        annotation_time,
                    ),
                    height=620,
                    width="stretch",
                )
                st.caption(
                    "Clases: jugador, portero, árbitro, asistente y balón. "
                    "No crees clases Equipo 1/Equipo 2 ni Defensa/Medio/Delantero."
                )
            except Exception as exc:
                st.error(f"No se pudo preparar el anotador: {exc}")

    stored_calibration = load_calibration(video_path, team=club_team)
    effective_calibration = (
        calibration.strip()
        or st.session_state.get(guided_state_key)
        or stored_calibration
    )
    if effective_calibration:
        try:
            correspondences = parse_calibration_correspondences(effective_calibration)
            st.success(f"Calibración lista · {len(correspondences[0])} referencias.")
            if st.button(
                "Guardar calibración para este vídeo",
                key=f"save_calibration_{current_video_fingerprint}",
            ):
                saved_path = save_calibration(
                    video_path,
                    effective_calibration,
                    team=club_team,
                )
                st.success(f"Calibración guardada: {saved_path}")
        except ValueError as exc:
            st.error(f"Calibración no válida: {exc}")
    else:
        st.info(
            "Sin calibración: el mapa y los roles funcionan de forma relativa, "
            "pero no se mostrarán distancias como metros."
        )

    saved_corrections = load_corrections(correction_path(video_path, team=club_team))
    configuration = {
        "pipeline_version": PIPELINE_CACHE_VERSION,
        "club_team": club_team,
        "model_path": model_path,
        "confidence": float(confidence),
        "sample_stride": int(stride),
        "calibration": effective_calibration,
        "automatic_calibration": automatic_calibration,
        "max_seconds": float(max_seconds) if max_seconds else None,
        "device": device_choice,
        "team_colour_blue": team_colour_blue if use_kit_colours else None,
        "team_colour_red": team_colour_red if use_kit_colours else None,
        "formation_blue": formation_blue,
        "formation_red": formation_red,
        "attack_blue": attack_blue,
        "attack_red": attack_red,
        "switch_ends_at_halftime": switch_ends_at_halftime,
        "halftime_s": halftime_s if switch_ends_at_halftime else None,
        "corrections": [vars(item) for item in saved_corrections.players],
    }
    current_analysis_key = analysis_key(video_path, configuration)
    previous_result = st.session_state.get("analysis_result")
    same_video_result = (
        previous_result is not None
        and st.session_state.get("analysis_video_fingerprint") == current_video_fingerprint
        and st.session_state.get("analysis_club_team") == club_team
    )
    pending_changes = (
        same_video_result
        and st.session_state.get("analysis_key") != current_analysis_key
    )
    analyze_label = (
        "Reanalizar con los cambios preparados"
        if same_video_result
        else "Analizar vídeo"
    )
    if st.button(
        analyze_label,
        type="primary",
        width="stretch",
        key=f"analyze_{current_video_fingerprint}",
    ):
        progress = st.progress(0.0)
        status = st.empty()

        def on_progress(value: float, message: str) -> None:
            progress.progress(value)
            status.caption(message)

        try:
            result = load_analysis_cache(current_analysis_key, team=club_team)
            if result is None:
                result = analyze_video(
                    video_path,
                    model_path=model_path,
                    confidence=confidence,
                    sample_stride=stride,
                    calibration_points=effective_calibration,
                    max_seconds=max_seconds or None,
                    device=device_choice,
                    progress_callback=on_progress,
                    source_name=source_name,
                    corrections=saved_corrections,
                    formation_blue=formation_blue,
                    formation_red=formation_red,
                    attack_blue=attack_blue,
                    attack_red=attack_red,
                    automatic_calibration=automatic_calibration,
                    halftime_s=halftime_s if switch_ends_at_halftime else None,
                    switch_ends_at_halftime=switch_ends_at_halftime,
                    team_colour_blue=team_colour_blue if use_kit_colours else None,
                    team_colour_red=team_colour_red if use_kit_colours else None,
                )
                save_analysis_cache(current_analysis_key, result, team=club_team)
                status.caption("Análisis procesado y guardado en caché.")
            else:
                progress.progress(1.0)
                status.caption("Resultado recuperado de caché; el modelo no se ejecutó otra vez.")
            st.session_state["analysis_result"] = result
            st.session_state["analysis_key"] = current_analysis_key
            st.session_state["analysis_video_fingerprint"] = current_video_fingerprint
            st.session_state["analysis_club_team"] = club_team
            export_analysis_bundle(
                result,
                video_path,
                current_analysis_key,
                team=club_team,
            )
            previous_result = result
            same_video_result = True
            pending_changes = False
        except Exception as exc:
            st.error(f"No se pudo analizar el vídeo: {exc}")
            st.exception(exc)

    if same_video_result and previous_result is not None:
        if pending_changes:
            st.warning(
                "Hay cambios pendientes. Debajo se conserva el último análisis "
                "válido; pulsa **Reanalizar con los cambios preparados** cuando termines."
            )
        render_dashboard(
            swapped_display_result(previous_result, swap_teams),
            video_path,
            club_team,
        )


if __name__ == "__main__":
    main()
