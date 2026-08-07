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

from football_analytics.geometry import parse_calibration_correspondences
from football_analytics.ball_zones import (
    BallZoneInterval,
    build_ball_zone_timeline,
    filter_tracks_by_ball_zone,
    load_ball_intervals,
    save_ball_intervals,
)
from football_analytics.corrections import (
    DEFENSIVE_ORDER_TEMPLATES,
    TACTICAL_POSITIONS,
    CorrectionSet,
    DefensiveLineSelection,
    HeatmapSettings,
    IdentityCorrection,
    PlayerCorrection,
    TeamColourCalibration,
    apply_manual_assignments,
    build_role_correction_export,
    load_corrections,
    save_corrections,
)
from football_analytics.assignments import assign_tactical_roster
from football_analytics.defensive_line import (
    build_defensive_line_metrics,
    defensive_interval_summary,
    defensive_line_snapshot,
    defensive_snapshot_metrics,
)
from football_analytics.club import ensure_club_workspace, team_directory, team_name
from football_analytics.config import CENTRAL_WEIGHTS_DIR, DEFAULT_MODEL_PATH
from football_analytics.interactive_video import (
    build_interactive_video_html,
    prepare_static_tracking_data,
    prepare_static_video,
)
from football_analytics.manual_annotation import build_manual_annotation_html
from football_analytics.heatmaps import export_heatmap_png, heatmap_matrix, valid_heatmap_positions, visible_time_s
from football_analytics.jobs import RenderJobManager
from football_analytics.logging_config import configure_logging
from football_analytics.metrics import build_player_summary
from football_analytics.pipeline import (
    PIPELINE_CACHE_VERSION,
    AnalysisResult,
    analyze_video,
    device_diagnostics,
    resolve_device,
)
from football_analytics.team_classifier import (
    reclassify_teams_from_anchors,
    restore_automatic_team_assignments,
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
from football_analytics.trajectory import valid_tactical_positions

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
    pitch_length_m: float = 105.0,
    pitch_width_m: float = 68.0,
    defensive_selection: DefensiveLineSelection | None = None,
    attack_direction: str = "+x",
) -> go.Figure:
    """Render the main 2D field without inferring any tactical line."""

    length, width = float(pitch_length_m), float(pitch_width_m)
    visual = valid_tactical_positions(tracks, minimum_confidence=0.20, include_estimated=True)
    visual = visual[
        visual.get("team", pd.Series(index=visual.index, dtype=object)).isin(["Azul", "Rojo", "Sin asignar"])
        & pd.to_numeric(visual.get("x_m"), errors="coerce").between(0.0, length)
        & pd.to_numeric(visual.get("y_m"), errors="coerce").between(0.0, width)
    ].copy()
    fig = go.Figure()
    if show_heatmap and not visual.empty:
        source = visual
        if selected_track is not None:
            identity = "internal_id" if "internal_id" in source else "track_id"
            source = source[pd.to_numeric(source[identity], errors="coerce").eq(selected_track)]
        matrix = heatmap_matrix(
            source,
            bins_x=84,
            bins_y=54,
            smoothing_sigma=1.8,
            pitch_length_m=length,
            pitch_width_m=width,
        )
        fig.add_trace(go.Heatmap(
            x=np.linspace(0, length, matrix.shape[1]),
            y=np.linspace(0, width, matrix.shape[0]),
            z=matrix,
            colorscale=[[0, "rgba(255,255,255,0)"], [0.35, "#60a5fa"], [1, "#ef4444"]],
            opacity=0.55,
            showscale=True,
            colorbar=dict(title="Densidad"),
            hovertemplate="x %{x:.1f} · y %{y:.1f}<extra>Densidad</extra>",
        ))

    penalty_top = min(13.84, width * 0.25)
    penalty_bottom = width - penalty_top
    penalty_depth = min(16.5, length * 0.18)
    shapes = [
        dict(type="rect", x0=0, y0=0, x1=length, y1=width, line=dict(color="#143D2A", width=3), fillcolor="#E9F5E8", layer="below"),
        dict(type="line", x0=length / 2, y0=0, x1=length / 2, y1=width, line=dict(color="#6B8F71", width=2), layer="below"),
        dict(type="circle", x0=length / 2 - 9.15, y0=width / 2 - 9.15, x1=length / 2 + 9.15, y1=width / 2 + 9.15, line=dict(color="#6B8F71", width=2), layer="below"),
        dict(type="rect", x0=0, y0=penalty_top, x1=penalty_depth, y1=penalty_bottom, line=dict(color="#6B8F71", width=2), layer="below"),
        dict(type="rect", x0=length - penalty_depth, y0=penalty_top, x1=length, y1=penalty_bottom, line=dict(color="#6B8F71", width=2), layer="below"),
    ]
    if visual.empty:
        display = visual
    elif selected_time is None:
        identity = "internal_id" if "internal_id" in visual else "track_id"
        display = visual.sort_values("frame").groupby(["team", identity], as_index=False).tail(1)
    else:
        nearest_frame = visual.loc[(visual["time_s"].astype(float) - float(selected_time)).abs().idxmin(), "frame"]
        display = visual[visual["frame"].eq(nearest_frame)].copy()

    if defensive_selection is not None and selected_time is not None:
        snapshot = defensive_line_snapshot(tracks, defensive_selection, time_s=selected_time)
        if len(snapshot) >= 2:
            for previous, current in zip(snapshot.iloc[:-1].itertuples(), snapshot.iloc[1:].itertuples()):
                estimated = previous.status == "interpolated" or current.status == "interpolated"
                fig.add_trace(go.Scatter(
                    x=[previous.x_m, current.x_m], y=[previous.y_m, current.y_m],
                    mode="lines", showlegend=False,
                    line=dict(color=TEAM_COLORS.get(defensive_selection.team, "#334155"), width=5, dash="dash" if estimated else "solid"),
                    hovertemplate="Línea defensiva manual<extra></extra>",
                ))

    for team, group in display.groupby("team", sort=False):
        identity = group.get("internal_id", group["track_id"])
        numbers = group.get("slot_number", pd.Series(index=group.index, dtype=float))
        positions = group.get("tactical_position", pd.Series("Sin asignar", index=group.index))
        labels = [f"{int(number) if pd.notna(number) else '?'} · {position}" for number, position in zip(numbers, positions)]
        customdata = np.column_stack([identity.astype(str), group["track_id"].astype(str), group["confidence"], positions.astype(str)])
        estimated = group.get("status", pd.Series("visible", index=group.index)).eq("interpolated")
        fig.add_trace(go.Scatter(
            x=group["x_m"], y=group["y_m"], mode="markers+text", name=team,
            text=labels, textposition="top center",
            marker=dict(
                size=np.where(estimated, 11, 14), color=TEAM_COLORS.get(team, "#A0AEC0"),
                opacity=np.where(estimated, 0.42, 1.0),
                symbol=np.where(estimated, "circle-open", "circle"),
                line=dict(color="white", width=1.5),
            ),
            customdata=customdata,
            hovertemplate="ID %{customdata[0]} · Track %{customdata[1]}<br>%{customdata[3]} · confianza %{customdata[2]:.2f}<br>x %{x:.1f} · y %{y:.1f}<extra></extra>",
        ))

    if selected_track is not None and not visual.empty:
        identity = "internal_id" if "internal_id" in visual else "track_id"
        path = visual[pd.to_numeric(visual[identity], errors="coerce").eq(selected_track)].sort_values("frame")
        if not path.empty:
            fig.add_trace(go.Scatter(x=path["x_m"], y=path["y_m"], mode="lines", name=f"Trayectoria ID {selected_track}", line=dict(color="#111827", width=3), opacity=0.75))

    arrow = "→" if attack_direction == "+x" else "←"
    fig.add_annotation(x=length / 2, y=width + 3.5, text=f"Dirección de ataque {arrow}", showarrow=False, font=dict(size=13))
    fig.update_layout(shapes=shapes, height=610, margin=dict(l=20, r=20, t=30, b=20), legend=dict(orientation="h", y=1.08), hovermode="closest")
    fig.update_xaxes(range=[-4, length + 4], title="Longitud del campo", fixedrange=True)
    fig.update_yaxes(range=[-4, width + 6], title="Anchura del campo", scaleanchor="x", scaleratio=1, fixedrange=True)
    return fig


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
        selectable_ids = display.get("internal_id", display["track_id"])
        customdata = [[int(identity)] for identity in selectable_ids]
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
                hovertemplate="ID %{customdata[0]} · %{text}<extra>Haz clic para corregir</extra>",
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


@st.fragment(run_every=1.0)
def render_video_export_panel(result: AnalysisResult, source_path: Path, club_team: str) -> None:
    st.subheader("Vídeo anotado")
    include_export_map = st.checkbox("Incluir mini mapa 2D", value=True, key="include_export_map")
    corrections = load_corrections(correction_path(source_path, team=club_team))
    if corrections.defensive_lines:
        st.caption("El MP4 incluirá únicamente las líneas defensivas confirmadas manualmente.")
    else:
        st.caption("No hay línea defensiva manual; el MP4 no conectará jugadores automáticamente.")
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
                source_path,
                result.tracks,
                annotated_path,
                result.fps,
                result.sample_stride,
                result.calibrated,
                result.total_frames,
                include_map=include_export_map,
                defensive_lines=corrections.defensive_lines,
                pitch_length_m=result.pitch_length_m,
                pitch_width_m=result.pitch_width_m,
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


def _apply_saved_corrections_live(result: AnalysisResult, corrections: CorrectionSet) -> None:
    """Refresh metadata without running detection or tracking again."""

    tracks = result.tracks
    if corrections.team_colours.active:
        tracks = reclassify_teams_from_anchors(
            tracks,
            corrections.team_colours.blue_anchor_ids,
            corrections.team_colours.red_anchor_ids,
            corrections.team_colours.minimum_confidence,
        )
    else:
        tracks = restore_automatic_team_assignments(tracks)
    tracks = assign_tactical_roster(
        tracks,
        corrections=corrections,
        attack_blue=corrections.attack_blue,
        attack_red=corrections.attack_red,
        sample_stride=result.sample_stride,
        calibrated=result.calibrated,
        halftime_s=corrections.halftime_s,
        switch_ends_at_halftime=corrections.switch_ends_at_halftime,
        pitch_length_m=result.pitch_length_m,
        pitch_width_m=result.pitch_width_m,
    )
    result.tracks = apply_manual_assignments(tracks, corrections)
    result.player_summary = build_player_summary(
        result.tracks,
        result.fps / max(result.sample_stride, 1),
        result.calibrated,
        pitch_length_m=result.pitch_length_m,
        pitch_width_m=result.pitch_width_m,
    )
    metric_frames = [
        build_defensive_line_metrics(
            result.tracks,
            selection,
            calibrated=result.calibrated,
            pitch_length_m=result.pitch_length_m,
            pitch_width_m=result.pitch_width_m,
            base_attack_direction=corrections.attack_blue if selection.team == "Azul" else corrections.attack_red,
            halftime_s=corrections.halftime_s,
            switch_ends_at_halftime=corrections.switch_ends_at_halftime,
        )
        for selection in corrections.defensive_lines
    ]
    result.line_metrics = pd.concat(
        [frame for frame in metric_frames if not frame.empty],
        ignore_index=True,
    ) if any(not frame.empty for frame in metric_frames) else result.line_metrics.iloc[0:0].copy()


def render_team_editor(result: AnalysisResult, source_path: Path, club_team: str) -> None:
    """Calibrate both kits and correct individual team identities without YOLO."""

    players = result.tracks[result.tracks["role"].eq("Jugador")].copy()
    if players.empty:
        st.info("No hay jugadores detectados que separar por equipos.")
        return
    path = correction_path(source_path, team=club_team)
    corrections = load_corrections(path)
    identity_column = "internal_id" if "internal_id" in players else "track_id"
    players[identity_column] = pd.to_numeric(players[identity_column], errors="coerce")
    players = players.dropna(subset=[identity_column]).copy()
    players[identity_column] = players[identity_column].astype(int)
    identities = sorted(int(value) for value in players[identity_column].unique())
    video_key = video_fingerprint(source_path)

    st.subheader("Equipos y equipaciones")
    st.write(
        "El detector localiza jugadores; esta etapa aprende los dos colores reales de camiseta del partido. "
        "Los nombres Azul y Rojo son solo colores de visualización, no clases de Roboflow."
    )
    assigned_a = int(players["team"].eq("Azul").sum())
    assigned_b = int(players["team"].eq("Rojo").sum())
    ambiguous = int((~players["team"].isin(["Azul", "Rojo"])).sum())
    stats = st.columns(4)
    stats[0].metric("Equipo A · azul", f"{assigned_a:,}")
    stats[1].metric("Equipo B · rojo", f"{assigned_b:,}")
    stats[2].metric("Sin asignar", f"{ambiguous:,}")
    stats[3].metric("Asignación segura", f"{100.0 * (assigned_a + assigned_b) / max(len(players), 1):.1f}%")
    st.caption("Las cifras son observaciones en frames, no el número de futbolistas de la plantilla.")

    team_time = st.slider(
        "Instante para elegir muestras de camiseta",
        0.0,
        max(float(result.duration_s), 0.1),
        0.0,
        max(0.04, 1.0 / max(result.fps, 1.0)),
        key=f"team_edit_time_{video_key}",
    )
    nearest = int(players.loc[(players["time_s"] - team_time).abs().idxmin(), "frame"])
    frame_rows = players[players["frame"].eq(nearest)].copy()
    selector_key = f"team_identity_{video_key}"
    try:
        frame = read_video_frame(str(source_path), team_time)
        event = st.plotly_chart(
            role_correction_figure(frame, frame_rows),
            width="stretch",
            key=f"team_video_select_{video_key}",
            on_select="rerun",
            selection_mode="points",
            config={"displayModeBar": False},
        )
        selected_from_plot = selected_track_from_plotly(event)
        if selected_from_plot in identities:
            st.session_state[selector_key] = selected_from_plot
    except Exception as exc:
        st.warning(f"No se pudo mostrar el frame seleccionable: {exc}")

    def dominant_text(values: pd.Series, fallback: str) -> str:
        values = values.dropna().astype(str)
        return str(values.mode().iloc[0]) if not values.empty else fallback

    summaries: dict[int, dict[str, object]] = {}
    for identity, group in players.groupby(identity_column):
        confidence_values = (
            pd.to_numeric(group["team_confidence"], errors="coerce").fillna(0.0)
            if "team_confidence" in group
            else pd.Series(0.0, index=group.index)
        )
        summaries[int(identity)] = {
            "team": dominant_text(group.get("team", pd.Series(dtype=object)), "Sin asignar"),
            "confidence": float(confidence_values.mean()),
            "observations": int(len(group)),
            "source": dominant_text(group.get("team_source", pd.Series(dtype=object)), "sin datos"),
        }

    def identity_label(value: int) -> str:
        item = summaries[int(value)]
        return (
            f"ID {value} · {item['team']} · confianza {item['confidence']:.0%} "
            f"· {item['observations']} muestras"
        )

    if st.session_state.get(selector_key) not in identities:
        st.session_state[selector_key] = identities[0]
    selected = st.selectbox("Jugador seleccionado", identities, format_func=identity_label, key=selector_key)
    selected_summary = summaries[int(selected)]
    st.info(
        f"ID {selected}: {selected_summary['team']} · confianza de equipación "
        f"{selected_summary['confidence']:.0%} · origen: {selected_summary['source']}"
    )

    st.markdown("#### Calibrar los dos colores con ejemplos reales")
    st.caption(
        "Elige uno o varios jugadores cuya camiseta se vea bien para cada equipo. "
        "La aplicación recalculará todos los tracks guardados sin repetir la detección."
    )
    saved_blue = [value for value in corrections.team_colours.blue_anchor_ids if value in identities]
    saved_red = [value for value in corrections.team_colours.red_anchor_ids if value in identities]
    blue_anchor_key = f"blue_kit_anchors_{video_key}"
    red_anchor_key = f"red_kit_anchors_{video_key}"
    if blue_anchor_key not in st.session_state:
        st.session_state[blue_anchor_key] = saved_blue
    if red_anchor_key not in st.session_state:
        st.session_state[red_anchor_key] = saved_red
    quick_samples = st.columns(2)
    add_blue_sample = quick_samples[0].button(
        "Usar el jugador seleccionado como muestra A",
        key=f"add_blue_sample_{video_key}_{selected}",
    )
    add_red_sample = quick_samples[1].button(
        "Usar el jugador seleccionado como muestra B",
        key=f"add_red_sample_{video_key}_{selected}",
    )
    if add_blue_sample:
        st.session_state[blue_anchor_key] = sorted(set(st.session_state[blue_anchor_key]) | {int(selected)})
        st.session_state[red_anchor_key] = [value for value in st.session_state[red_anchor_key] if value != int(selected)]
    if add_red_sample:
        st.session_state[red_anchor_key] = sorted(set(st.session_state[red_anchor_key]) | {int(selected)})
        st.session_state[blue_anchor_key] = [value for value in st.session_state[blue_anchor_key] if value != int(selected)]
    sample_columns = st.columns(2)
    blue_anchors = sample_columns[0].multiselect(
        "Muestras del equipo A · se mostrará azul",
        identities,
        default=saved_blue,
        format_func=identity_label,
        key=blue_anchor_key,
    )
    red_anchors = sample_columns[1].multiselect(
        "Muestras del equipo B · se mostrará rojo",
        identities,
        default=saved_red,
        format_func=identity_label,
        key=red_anchor_key,
    )
    minimum_confidence = st.slider(
        "Confianza mínima para asignar equipo",
        0.0,
        0.60,
        float(corrections.team_colours.minimum_confidence),
        0.01,
        help="Cuanto mayor sea, más jugadores dudosos quedarán en gris en vez de entrar en el equipo incorrecto.",
        key=f"team_minimum_confidence_{video_key}",
    )
    calibration_actions = st.columns(2)
    recalibrate = calibration_actions[0].button(
        "Recalibrar equipos sin ejecutar YOLO",
        type="primary",
        key=f"recalibrate_teams_{video_key}",
    )
    clear_calibration = calibration_actions[1].button(
        "Volver a la clasificación automática",
        key=f"clear_team_calibration_{video_key}",
    )
    if recalibrate:
        try:
            corrections.team_colours = TeamColourCalibration(
                blue_anchor_ids=[int(value) for value in blue_anchors],
                red_anchor_ids=[int(value) for value in red_anchors],
                minimum_confidence=float(minimum_confidence),
            )
            corrections.validate()
            _apply_saved_corrections_live(result, corrections)
            save_corrections(path, corrections)
            st.success("Equipaciones recalibradas y guardadas para este partido.")
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))
    if clear_calibration:
        corrections.team_colours = TeamColourCalibration(minimum_confidence=float(minimum_confidence))
        _apply_saved_corrections_live(result, corrections)
        save_corrections(path, corrections)
        st.session_state.pop(blue_anchor_key, None)
        st.session_state.pop(red_anchor_key, None)
        st.success("Se han eliminado las muestras manuales de equipación.")
        st.rerun()

    st.markdown("#### Corregir solamente el jugador seleccionado")
    correction_actions = st.columns(3)
    force_blue = correction_actions[0].button("Asignar al equipo A", key=f"force_blue_{video_key}_{selected}")
    force_red = correction_actions[1].button("Asignar al equipo B", key=f"force_red_{video_key}_{selected}")
    restore_player = correction_actions[2].button("Quitar corrección manual", key=f"restore_team_{video_key}_{selected}")
    if force_blue or force_red:
        existing = corrections.by_track().get(int(selected))
        values = vars(existing).copy() if existing else {"track_id": int(selected)}
        values.update({"track_id": int(selected), "team": "Azul" if force_blue else "Rojo", "locked": True})
        replacement = PlayerCorrection(**values)
        corrections.players = [item for item in corrections.players if int(item.track_id) != int(selected)] + [replacement]
        try:
            save_corrections(path, corrections)
            _apply_saved_corrections_live(result, corrections)
            st.success("Equipo corregido y bloqueado para esta identidad.")
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))
    if restore_player:
        existing = corrections.by_track().get(int(selected))
        if existing:
            values = vars(existing).copy()
            values["team"] = None
            values["locked"] = False
            replacement = PlayerCorrection(**values)
            corrections.players = [item for item in corrections.players if int(item.track_id) != int(selected)] + [replacement]
            save_corrections(path, corrections)
            _apply_saved_corrections_live(result, corrections)
            st.success("Se ha restaurado la clasificación de equipación para este jugador.")
            st.rerun()

    table = pd.DataFrame([
        {
            "ID": identity,
            "Equipo": values["team"],
            "Confianza equipación": round(float(values["confidence"]), 3),
            "Observaciones": values["observations"],
            "Origen": values["source"],
        }
        for identity, values in summaries.items()
    ]).sort_values(["Equipo", "ID"])
    st.dataframe(table, width="stretch", hide_index=True)


def render_tactical_position_editor(result: AnalysisResult, source_path: Path, club_team: str) -> None:
    """Coach-owned tactical position and identity editor."""

    players = result.tracks[result.tracks["role"].eq("Jugador")].copy()
    if players.empty:
        st.info("No hay jugadores detectados que editar.")
        return
    path = correction_path(source_path, team=club_team)
    corrections = load_corrections(path)
    identity_column = "internal_id" if "internal_id" in players else "track_id"
    identities = sorted(int(value) for value in pd.to_numeric(players[identity_column], errors="coerce").dropna().unique())
    video_key = video_fingerprint(source_path)
    st.subheader("Editar posiciones tácticas")
    st.caption(
        "La posición es una decisión del entrenador y tiene prioridad permanente sobre cualquier dato automático. "
        "Guardar no vuelve a ejecutar YOLO."
    )
    correction_time = st.slider(
        "Instante de edición",
        min_value=0.0,
        max_value=max(float(result.duration_s), 0.1),
        value=0.0,
        step=max(0.04, 1.0 / max(result.fps, 1.0)),
        key=f"tactical_edit_time_{video_key}",
    )
    frame_index = int(players.loc[(players["time_s"] - correction_time).abs().idxmin(), "frame"])
    frame_rows = players[players["frame"].eq(frame_index)].copy()
    selection_events: list[object] = []
    video_column, map_column = st.columns(2)
    with video_column:
        try:
            frame = read_video_frame(str(source_path), correction_time)
            selection_events.append(st.plotly_chart(
                role_correction_figure(frame, frame_rows),
                width="stretch",
                key=f"tactical_video_select_{video_key}",
                on_select="rerun",
                selection_mode="points",
                config={"displayModeBar": False},
            ))
        except Exception as exc:
            st.warning(f"No se pudo mostrar el frame seleccionable: {exc}")
    with map_column:
        selection_events.append(st.plotly_chart(
            pitch_figure(
                result.tracks,
                correction_time,
                pitch_length_m=result.pitch_length_m,
                pitch_width_m=result.pitch_width_m,
            ),
            width="stretch",
            key=f"tactical_map_select_{video_key}",
            on_select="rerun",
            selection_mode="points",
            config={"displayModeBar": False},
        ))
    selector_key = f"tactical_identity_{video_key}"
    for event in selection_events:
        selected_from_plot = selected_track_from_plotly(event)
        if selected_from_plot in identities:
            st.session_state[selector_key] = selected_from_plot
    if st.session_state.get(selector_key) not in identities:
        st.session_state[selector_key] = identities[0]

    def identity_label(value: int) -> str:
        group = players[pd.to_numeric(players[identity_column], errors="coerce").eq(value)].sort_values("frame")
        last = group.iloc[-1]
        name = str(last.get("player_name") or "").strip()
        team = str(last.get("team", "Sin asignar"))
        number = last.get("slot_number")
        return f"{name + ' · ' if name else ''}{team} · Nº {int(number) if pd.notna(number) else '?'} · ID {value}"

    selected = st.selectbox("Jugador seleccionado", identities, format_func=identity_label, key=selector_key)
    group = players[pd.to_numeric(players[identity_column], errors="coerce").eq(selected)].sort_values("frame")
    last = group.iloc[-1]
    existing = corrections.by_track().get(selected)
    default_team = existing.team if existing and existing.team else str(last.get("team", "Azul"))
    default_team = default_team if default_team in {"Azul", "Rojo"} else "Azul"
    default_number = int(existing.number) if existing and existing.number else int(last.get("slot_number") or 1)
    default_position = existing.tactical_position if existing and existing.tactical_position else str(last.get("tactical_position", "Sin asignar"))
    position_options = ["Sin asignar", *TACTICAL_POSITIONS]
    if default_position not in position_options:
        default_position = "Otra posición personalizada" if existing and existing.custom_position else "Sin asignar"
    with st.form(f"tactical_assignment_{video_key}_{selected}", border=True):
        left, middle, right = st.columns(3)
        team = left.selectbox("Equipo", ["Azul", "Rojo"], index=["Azul", "Rojo"].index(default_team))
        number = middle.number_input("Número táctico", 1, 11, default_number, 1)
        position = right.selectbox("Posición táctica", position_options, index=position_options.index(default_position))
        custom_position = st.text_input(
            "Posición personalizada",
            value=existing.custom_position if existing and existing.custom_position else "",
            disabled=position != "Otra posición personalizada",
        )
        name_column, shirt_column = st.columns(2)
        player_name = name_column.text_input("Nombre (opcional)", value=existing.player_name if existing and existing.player_name else "")
        shirt_number = shirt_column.text_input("Dorsal real (opcional)", value=existing.shirt_number if existing and existing.shirt_number else "")
        goalkeeper = st.checkbox("Es portero", value=bool(existing.goalkeeper if existing else position == "Portero"))
        locked = st.checkbox("Bloquear esta asignación", value=True if existing is None else bool(existing.locked))
        save_assignment = st.form_submit_button("Guardar asignación", type="primary")
    actions = st.columns(2)
    remove_assignment = actions[0].button("Eliminar asignación", key=f"remove_assignment_{selected}")
    if save_assignment:
        is_goalkeeper = goalkeeper or position == "Portero"
        replacement = PlayerCorrection(
            track_id=int(selected),
            team=team,
            number=1 if is_goalkeeper else int(number),
            tactical_position="Portero" if is_goalkeeper else (position if position != "Sin asignar" else None),
            custom_position=custom_position.strip() or None,
            player_name=player_name.strip() or None,
            shirt_number=shirt_number.strip() or None,
            goalkeeper=is_goalkeeper,
            locked=locked,
        )
        corrections.players = [item for item in corrections.players if int(item.track_id) != int(selected)] + [replacement]
        try:
            save_corrections(path, corrections)
            _apply_saved_corrections_live(result, corrections)
            st.success(f"Asignación guardada y aplicada: {path}")
        except ValueError as exc:
            st.error(str(exc))
    if remove_assignment:
        corrections.players = [item for item in corrections.players if int(item.track_id) != int(selected)]
        save_corrections(path, corrections)
        _apply_saved_corrections_live(result, corrections)
        st.success("Asignación eliminada.")

    with st.expander("Corregir o fusionar identidades de tracking"):
        st.write("Vincula un track fragmentado con la identidad correcta, opcionalmente solo durante un intervalo de frames.")
        with st.form(f"identity_link_{video_key}"):
            source_track = st.selectbox("Track de origen", sorted(int(value) for value in players["track_id"].unique()))
            target_identity = st.selectbox("Identidad correcta", identities)
            frame_columns = st.columns(2)
            start_frame = frame_columns[0].number_input("Desde frame", min_value=0, value=0, step=1)
            end_frame_value = frame_columns[1].number_input("Hasta frame (0 = final)", min_value=0, value=0, step=1)
            save_link = st.form_submit_button("Guardar corrección de identidad")
        if save_link:
            link = IdentityCorrection(
                source_track_id=int(source_track),
                target_track_id=int(target_identity),
                start_frame=int(start_frame),
                end_frame=int(end_frame_value) if end_frame_value > 0 else None,
            )
            corrections.identity_corrections = [
                item for item in corrections.identity_corrections
                if not (item.source_track_id == link.source_track_id and item.start_frame == link.start_frame)
            ] + [link]
            try:
                save_corrections(path, corrections)
                _apply_saved_corrections_live(result, corrections)
                st.success("Identidad corregida sin volver a procesar el vídeo.")
            except ValueError as exc:
                st.error(str(exc))
        if corrections.identity_corrections:
            st.dataframe(pd.DataFrame([vars(item) for item in corrections.identity_corrections]), hide_index=True, width="stretch")

    if corrections.players:
        st.dataframe(pd.DataFrame([vars(item) for item in corrections.players]), width="stretch", hide_index=True)
        examples = build_role_correction_export(result.tracks, corrections)
        if not examples.empty:
            st.download_button("Descargar decisiones del entrenador", examples.to_csv(index=False).encode("utf-8-sig"), "asignaciones_tacticas.csv", "text/csv")


def render_defensive_line_editor(result: AnalysisResult, source_path: Path, club_team: str) -> None:
    """Create and inspect a coach-selected defensive line of 3, 4 or 5."""

    players = result.tracks[result.tracks["role"].eq("Jugador")].copy()
    if players.empty:
        st.info("No hay jugadores para crear la línea defensiva.")
        return
    path = correction_path(source_path, team=club_team)
    corrections = load_corrections(path)
    identity_column = "internal_id" if "internal_id" in players else "track_id"
    identities = sorted(int(value) for value in pd.to_numeric(players[identity_column], errors="coerce").dropna().unique())
    labels: dict[int, str] = {}
    for identity, group in players.groupby(identity_column):
        row = group.sort_values("frame").iloc[-1]
        labels[int(identity)] = f"{row.get('team', '?')} · Nº {int(row.slot_number) if pd.notna(row.get('slot_number')) else '?'} · ID {int(identity)} · {row.get('tactical_position', 'Sin asignar')}"
    st.subheader("Línea defensiva")
    st.caption("Solo se conectan los jugadores y el orden que tú confirmes; la posición momentánea no cambia la selección.")
    team = st.selectbox("Equipo de la línea", ["Azul", "Rojo"], key="defensive_team")
    team_identities = sorted(
        int(value)
        for value in pd.to_numeric(
            players.loc[players["team"].eq(team), identity_column],
            errors="coerce",
        ).dropna().unique()
    )
    if len(team_identities) < 3:
        st.warning(f"Solo hay {len(team_identities)} identidades asignadas a {team}; corrige primero los equipos.")
        return
    existing = corrections.defensive_line(team)
    count = st.radio("Número de defensores", [3, 4, 5], horizontal=True, index=([3, 4, 5].index(len(existing.track_ids)) if existing else 1))
    order = list(DEFENSIVE_ORDER_TEMPLATES[int(count)])
    chosen: list[int] = []
    columns = st.columns(int(count))
    for index, role_name in enumerate(order):
        default = existing.track_ids[index] if existing and len(existing.track_ids) == count and existing.track_ids[index] in team_identities else team_identities[min(index, len(team_identities) - 1)]
        chosen.append(columns[index].selectbox(role_name, team_identities, index=team_identities.index(default), format_func=lambda value: labels.get(value, f"ID {value}"), key=f"defender_{team}_{count}_{index}"))
    settings = st.columns(3)
    visible = settings[0].checkbox("Mostrar línea", value=True if existing is None else existing.visible)
    max_estimation = settings[1].number_input("Oclusión breve (frames)", 0, 30, existing.max_estimation_frames if existing else 6, 1)
    large_gap = settings[2].number_input("Avisar separación mayor de (m)", 3.0, 40.0, float(existing.large_gap_m if existing else 15.0), 0.5)
    actions = st.columns(2)
    save_line = actions[0].button("Confirmar línea defensiva", type="primary", key=f"save_defensive_{team}")
    delete_line = actions[1].button("Eliminar línea", key=f"delete_defensive_{team}")
    if save_line:
        selection = DefensiveLineSelection(team, [int(value) for value in chosen], order, visible, int(max_estimation), float(large_gap))
        corrections.defensive_lines = [item for item in corrections.defensive_lines if item.team != team] + [selection]
        try:
            save_corrections(path, corrections)
            _apply_saved_corrections_live(result, corrections)
            st.success("Línea defensiva guardada para este partido.")
            existing = selection
        except ValueError as exc:
            st.error(str(exc))
    if delete_line:
        corrections.defensive_lines = [item for item in corrections.defensive_lines if item.team != team]
        save_corrections(path, corrections)
        _apply_saved_corrections_live(result, corrections)
        existing = None
        st.success("Línea defensiva eliminada.")
    if existing is None:
        st.info("Confirma una selección para dibujar y medir la línea.")
        return
    instant = st.slider("Instante de consulta", 0.0, max(result.duration_s, 0.1), 0.0, max(0.04, 1.0 / max(result.fps, 1.0)), key=f"defense_time_{team}")
    direction = corrections.attack_blue if team == "Azul" else corrections.attack_red
    st.plotly_chart(pitch_figure(
        result.tracks,
        instant,
        pitch_length_m=result.pitch_length_m,
        pitch_width_m=result.pitch_width_m,
        defensive_selection=existing,
        attack_direction=direction,
    ), width="stretch")
    snapshot = defensive_line_snapshot(result.tracks, existing, time_s=instant)
    instant_metrics = defensive_snapshot_metrics(
        snapshot,
        existing,
        calibrated=result.calibrated,
        pitch_length_m=result.pitch_length_m,
        pitch_width_m=result.pitch_width_m,
        attack_direction=direction,
    )
    if not result.calibrated:
        st.warning("La línea se dibuja, pero las distancias quedan desactivadas hasta obtener una calibración válida.")
    elif instant_metrics.empty:
        st.info("No hay al menos dos defensores válidos en este instante.")
    else:
        st.dataframe(instant_metrics[["metric", "value_m", "estimated", "anomaly", "method"]], hide_index=True, width="stretch")
    interval = st.slider("Intervalo para promedios", 0.0, max(result.duration_s, 0.1), (0.0, max(result.duration_s, 0.1)), max(0.1, result.sample_stride / max(result.fps, 1.0)), key=f"defense_interval_{team}")
    metrics = build_defensive_line_metrics(
        result.tracks,
        existing,
        calibrated=result.calibrated,
        pitch_length_m=result.pitch_length_m,
        pitch_width_m=result.pitch_width_m,
        base_attack_direction=direction,
        halftime_s=corrections.halftime_s,
        switch_ends_at_halftime=corrections.switch_ends_at_halftime,
        start_s=interval[0],
        end_s=interval[1],
    )
    summary = defensive_interval_summary(metrics)
    if not summary.empty:
        st.subheader("Valores del intervalo")
        st.dataframe(summary, hide_index=True, width="stretch")


def render_heatmap_panel(result: AnalysisResult, source_path: Path, club_team: str) -> None:
    """Configurable, validated heatmaps for players, teams and manual positions."""

    if not result.calibrated:
        st.warning("Los mapas de calor métricos están desactivados hasta que la calibración alcance confianza suficiente.")
        return
    corrections_path = correction_path(source_path, team=club_team)
    corrections = load_corrections(corrections_path)
    players = result.tracks[result.tracks["role"].eq("Jugador")].copy()
    identity_column = "internal_id" if "internal_id" in players else "track_id"
    identities = sorted(int(value) for value in pd.to_numeric(players[identity_column], errors="coerce").dropna().unique())
    manual_positions = sorted(
        value for value in players.get("tactical_position", pd.Series(dtype=object)).dropna().astype(str).unique()
        if value != "Sin asignar"
    )
    scope = st.selectbox(
        "Ámbito",
        ["Un jugador", "Varios jugadores", "Equipo", "Posición táctica manual", "Todos los jugadores"],
    )
    selected_ids: list[int] = []
    selected_team: str | None = None
    selected_position: str | None = None
    if scope == "Un jugador":
        selected_ids = [st.selectbox("Jugador", identities, format_func=lambda value: f"ID {value}")]
    elif scope == "Varios jugadores":
        selected_ids = st.multiselect("Jugadores", identities, format_func=lambda value: f"ID {value}")
    elif scope == "Equipo":
        selected_team = st.selectbox("Equipo", ["Azul", "Rojo"])
    elif scope == "Posición táctica manual":
        if not manual_positions:
            st.info("Aún no hay posiciones tácticas asignadas manualmente.")
            return
        selected_position = st.selectbox("Posición", manual_positions)
    half = st.selectbox("Periodo", ["Partido completo", "Primera parte", "Segunda parte", "Intervalo manual"])
    interval = (0.0, max(result.duration_s, 0.1))
    if half == "Intervalo manual":
        interval = st.slider("Intervalo", 0.0, max(result.duration_s, 0.1), interval, max(0.1, result.sample_stride / max(result.fps, 1.0)))
    settings_columns = st.columns(4)
    resolution_x = settings_columns[0].number_input("Resolución X", 16, 300, int(corrections.heatmap.resolution_x), 4)
    smoothing = settings_columns[1].slider("Suavizado", 0.0, 10.0, float(corrections.heatmap.smoothing_sigma), 0.1)
    opacity = settings_columns[2].slider("Opacidad", 0.05, 1.0, float(corrections.heatmap.opacity), 0.05)
    minimum_confidence = settings_columns[3].slider("Confianza mínima", 0.0, 1.0, float(corrections.heatmap.minimum_confidence), 0.05)
    normalization = st.selectbox(
        "Normalización",
        ["visible_time", "samples", "none"],
        index=["visible_time", "samples", "none"].index(corrections.heatmap.normalization),
        format_func=lambda value: {"visible_time": "Por tiempo visible", "samples": "Por número de muestras", "none": "Sin normalizar"}[value],
    )
    orient_to_attack = st.checkbox("Orientar siempre hacia la portería rival", value=corrections.heatmap.orient_to_attack)
    resolution_y = max(10, int(round(int(resolution_x) * result.pitch_width_m / result.pitch_length_m)))
    settings = HeatmapSettings(int(resolution_x), resolution_y, float(smoothing), float(opacity), float(minimum_confidence), normalization, orient_to_attack)
    half_value = {"Primera parte": "first", "Segunda parte": "second"}.get(half, "all")
    kwargs: dict[str, object] = {
        "track_ids": selected_ids or None,
        "team": selected_team,
        "tactical_position": selected_position,
        "minimum_confidence": minimum_confidence,
        "pitch_length_m": result.pitch_length_m,
        "pitch_width_m": result.pitch_width_m,
        "halftime_s": corrections.halftime_s,
        "half": half_value,
        "orient_to_attack": orient_to_attack,
        "attack_blue": corrections.attack_blue,
        "attack_red": corrections.attack_red,
        "switch_ends_at_halftime": corrections.switch_ends_at_halftime,
    }
    if half == "Intervalo manual":
        kwargs["start_s"], kwargs["end_s"] = interval
    try:
        positions = valid_heatmap_positions(result.tracks, result.calibrated, **kwargs)
    except ValueError as exc:
        st.error(str(exc))
        return
    st.caption(f"Muestras válidas: {len(positions):,} · tiempo visible aproximado: {visible_time_s(positions):.1f} s")
    if positions.empty:
        st.info("No hay posiciones válidas con estos filtros.")
        return
    st.plotly_chart(pitch_figure(
        positions,
        show_heatmap=True,
        pitch_length_m=result.pitch_length_m,
        pitch_width_m=result.pitch_width_m,
    ), width="stretch")
    if st.button("Guardar configuración y exportar mapa", type="primary", key="export_tactical_heatmap"):
        corrections.heatmap = settings
        save_corrections(corrections_path, corrections)
        target = output_directory(source_path, st.session_state.get("analysis_key"), team=club_team)
        png_path = export_heatmap_png(
            positions,
            target / "mapa_calor.png",
            settings=settings,
            pitch_length_m=result.pitch_length_m,
            pitch_width_m=result.pitch_width_m,
        )
        positions.to_csv(target / "mapa_calor_datos.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(heatmap_matrix(
            positions,
            bins_x=settings.resolution_x,
            bins_y=settings.resolution_y,
            normalization=settings.normalization,
            smoothing_sigma=settings.smoothing_sigma,
            pitch_length_m=result.pitch_length_m,
            pitch_width_m=result.pitch_width_m,
        )).to_csv(target / "mapa_calor_matriz.csv", index=False, encoding="utf-8-sig")
        st.session_state["heatmap_png"] = str(png_path)
    exported = Path(st.session_state.get("heatmap_png", ""))
    if exported.is_file():
        st.image(str(exported), caption=str(exported))
        st.download_button("Descargar PNG", exported.read_bytes(), exported.name, "image/png")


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
    saved_correction_path = correction_path(source_path, team=club_team)
    corrections = load_corrections(saved_correction_path)
    _apply_saved_corrections_live(result, corrections)
    st.success(f"Análisis 2D preparado: {result.source_name}")
    for warning in result.warnings:
        st.warning(warning)
    players = result.tracks[result.tracks["role"].eq("Jugador")]
    assigned_players = players[players["team"].isin(["Azul", "Rojo"])]
    maximum_visible = int(assigned_players.groupby(["frame", "team"]).size().max()) if not assigned_players.empty else 0
    metrics = st.columns(6)
    metrics[0].metric("Duración", f"{result.duration_s:.1f} s")
    metrics[1].metric("Máx. visibles/equipo", str(maximum_visible))
    metrics[2].metric("Observaciones válidas", f"{int(result.tracks.get('coordinate_valid', pd.Series(True, index=result.tracks.index)).sum()):,}")
    metrics[3].metric("Calibración", f"Métrica · {result.calibration_quality:.0%}" if result.calibrated else f"No métrica · {result.calibration_quality:.0%}")
    metrics[4].metric("Campo", f"{result.pitch_length_m:g} × {result.pitch_width_m:g} m")
    metrics[5].metric("Inferencia", result.device)
    if result.tracks.empty:
        st.info("No hay datos que visualizar.")
        return
    unassigned_observations = int((~players["team"].isin(["Azul", "Rojo"])).sum()) if not players.empty else 0
    assignment_rate = 100.0 * (len(players) - unassigned_observations) / max(len(players), 1)
    if unassigned_observations:
        st.warning(
            f"Equipaciones: {assignment_rate:.1f}% asignado con seguridad y "
            f"{unassigned_observations:,} observaciones dudosas en gris. Usa la pestaña Equipos para calibrarlas."
        )
    else:
        st.caption(f"Equipaciones: {assignment_rate:.1f}% de las observaciones asignadas a un equipo.")
    identity_column = "internal_id" if "internal_id" in players else "track_id"
    identities = sorted(int(value) for value in pd.to_numeric(players[identity_column], errors="coerce").dropna().unique())
    selected_option = st.selectbox(
        "Jugador destacado",
        [None] + identities,
        format_func=lambda value: "Todos los jugadores" if value is None else f"ID {value}",
        help="El ID interno permanece estable cuando se guardan correcciones de identidad.",
    )
    selected_track = int(selected_option) if selected_option is not None else None
    tabs = st.tabs([
        "Vídeo + mapa 2D",
        "Mapa táctico 2D",
        "Equipos",
        "Editar posiciones tácticas",
        "Línea defensiva",
        "Mapas de calor",
        "Jugadores",
        "Datos / exportación",
    ])
    with tabs[0]:
        try:
            _, video_url = prepare_static_video(source_path)
            correction_version = saved_correction_path.stat().st_mtime_ns if saved_correction_path.is_file() else 0
            _, tracking_url = prepare_static_tracking_data(
                result.tracks,
                f"{st.session_state.get('analysis_key', 'analysis')}-{correction_version}",
            )
            st.iframe(build_interactive_video_html(
                result.tracks,
                video_url,
                result.fps,
                result.calibrated,
                homography=result.homography,
                defensive_lines=corrections.defensive_lines,
                pitch_length_m=result.pitch_length_m,
                pitch_width_m=result.pitch_width_m,
                calibration_quality=result.calibration_quality,
                attack_blue=corrections.attack_blue,
                attack_red=corrections.attack_red,
                halftime_s=corrections.halftime_s,
                switch_ends_at_halftime=corrections.switch_ends_at_halftime,
                data_url=tracking_url,
            ), height=850, width="stretch")
        except Exception as exc:
            st.error(f"No se pudo preparar el reproductor interactivo: {exc}")
            st.video(str(source_path))
    with tabs[1]:
        map_time = st.slider("Instante del mapa", 0.0, max(result.duration_s, 0.1), 0.0, max(0.04, 1.0 / max(result.fps, 1.0)), key="main_map_time")
        team_for_line = st.selectbox("Línea defensiva visible", ["Ninguna", "Azul", "Rojo"], key="main_map_line")
        selection = corrections.defensive_line(team_for_line) if team_for_line in {"Azul", "Rojo"} else None
        direction = corrections.attack_blue if team_for_line != "Rojo" else corrections.attack_red
        map_event = st.plotly_chart(pitch_figure(
            result.tracks,
            map_time,
            selected_track,
            pitch_length_m=result.pitch_length_m,
            pitch_width_m=result.pitch_width_m,
            defensive_selection=selection,
            attack_direction=direction,
        ), width="stretch", on_select="rerun", selection_mode="points", key="main_2d_map")
        clicked = selected_track_from_plotly(map_event)
        if clicked is not None:
            st.info(f"Jugador seleccionado en el mapa: ID {clicked}")
        st.caption("Solo aparecen posiciones visibles o estimaciones breves. No se crean jugadores fuera de plano.")
    with tabs[2]:
        render_team_editor(result, source_path, club_team)
    with tabs[3]:
        render_tactical_position_editor(result, source_path, club_team)
    with tabs[4]:
        render_defensive_line_editor(result, source_path, club_team)
    with tabs[5]:
        render_heatmap_panel(result, source_path, club_team)
    with tabs[6]:
        table = result.player_summary.copy()
        if selected_track is not None and "track_id" in table:
            matching = players[pd.to_numeric(players[identity_column], errors="coerce").eq(selected_track)]["track_id"].unique()
            table = table[table["track_id"].isin(matching)]
        st.dataframe(table, width="stretch", hide_index=True)
        if selected_track is not None:
            st.plotly_chart(pitch_figure(
                result.tracks,
                selected_track=selected_track,
                show_heatmap=True,
                pitch_length_m=result.pitch_length_m,
                pitch_width_m=result.pitch_width_m,
            ), width="stretch")
    with tabs[7]:
        export_files = export_analysis_bundle(result, source_path, st.session_state.get("analysis_key"), team=club_team)
        st.info(f"Resultados guardados en: {next(iter(export_files.values())).parent}")
        downloads = st.columns(4)
        downloads[0].download_button("Posiciones CSV", export_files["positions_csv"].read_bytes(), "posiciones.csv", "text/csv")
        downloads[1].download_button("Mediciones CSV", export_files["measurements_csv"].read_bytes(), "mediciones.csv", "text/csv")
        downloads[2].download_button("Resumen CSV", export_files["summary_csv"].read_bytes(), "resumen.csv", "text/csv")
        downloads[3].download_button("Análisis JSON", export_files["analysis_json"].read_bytes(), "analisis_futbol.json", "application/json")
        render_video_export_panel(result, source_path, club_team)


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
            st.caption("Cambia estos dos colores para cada partido; los valores iniciales son solo un ejemplo blanco/verde.")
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
            minimum_team_confidence = st.slider(
                "Confianza mínima de equipación",
                min_value=0.0,
                max_value=0.60,
                value=0.18,
                step=0.01,
                help=(
                    "Un valor mayor reduce mezclas entre equipos, pero deja más detecciones "
                    "en gris como 'Sin asignar'. Después puedes calibrarlas en la pestaña Equipos."
                ),
            )
            st.subheader("Campo y orientación")
            st.caption("Las posiciones tácticas y la línea defensiva se asignan manualmente después del análisis.")
            dimension_columns = st.columns(2)
            pitch_length_m = dimension_columns[0].number_input(
                "Longitud del campo (m)", min_value=80.0, max_value=120.0, value=105.0, step=0.5,
            )
            pitch_width_m = dimension_columns[1].number_input(
                "Anchura del campo (m)", min_value=45.0, max_value=90.0, value=68.0, step=0.5,
            )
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
3. Indica las dimensiones del campo y la dirección de ataque.
4. Carga el vídeo y pulsa **Analizar vídeo**.
5. Asigna posiciones y la línea defensiva manualmente; se aplican sin volver a ejecutar el modelo.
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
3. Indica qué punto real del campo es (`x_campo_m`, `y_campo_m`) usando las dimensiones configuradas.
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
                    {"referencia": "Punto conocido 2", "x_px": None, "y_px": None, "x_campo_m": pitch_length_m, "y_campo_m": 0.0},
                    {"referencia": "Punto conocido 3", "x_px": None, "y_px": None, "x_campo_m": pitch_length_m, "y_campo_m": pitch_width_m},
                    {"referencia": "Punto conocido 4", "x_px": None, "y_px": None, "x_campo_m": 0.0, "y_campo_m": pitch_width_m},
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
            correspondences = parse_calibration_correspondences(
                effective_calibration,
                pitch_length_m=pitch_length_m,
                pitch_width_m=pitch_width_m,
            )
            st.success(f"Calibración lista · {len(correspondences[0])} referencias.")
            if st.button(
                "Guardar calibración para este vídeo",
                key=f"save_calibration_{current_video_fingerprint}",
            ):
                saved_path = save_calibration(
                    video_path,
                    effective_calibration,
                    team=club_team,
                    pitch_length_m=pitch_length_m,
                    pitch_width_m=pitch_width_m,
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
    saved_corrections.video_key = current_video_fingerprint
    saved_corrections.attack_blue = attack_blue
    saved_corrections.attack_red = attack_red
    saved_corrections.halftime_s = float(halftime_s) if switch_ends_at_halftime else None
    saved_corrections.switch_ends_at_halftime = bool(switch_ends_at_halftime)
    saved_corrections.pitch_length_m = float(pitch_length_m)
    saved_corrections.pitch_width_m = float(pitch_width_m)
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
        "minimum_team_confidence": float(minimum_team_confidence),
        "pitch_length_m": float(pitch_length_m),
        "pitch_width_m": float(pitch_width_m),
        "attack_blue": attack_blue,
        "attack_red": attack_red,
        "switch_ends_at_halftime": switch_ends_at_halftime,
        "halftime_s": halftime_s if switch_ends_at_halftime else None,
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
            save_corrections(correction_path(video_path, team=club_team), saved_corrections)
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
                    attack_blue=attack_blue,
                    attack_red=attack_red,
                    automatic_calibration=automatic_calibration,
                    halftime_s=halftime_s if switch_ends_at_halftime else None,
                    switch_ends_at_halftime=switch_ends_at_halftime,
                    team_colour_blue=team_colour_blue if use_kit_colours else None,
                    team_colour_red=team_colour_red if use_kit_colours else None,
                    minimum_team_confidence=minimum_team_confidence,
                    pitch_length_m=pitch_length_m,
                    pitch_width_m=pitch_width_m,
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
            previous_result,
            video_path,
            club_team,
        )


if __name__ == "__main__":
    main()
