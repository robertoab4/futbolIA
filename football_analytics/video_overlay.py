"""Render coach-facing overlays back onto the original video."""

from __future__ import annotations

from pathlib import Path
import subprocess
from typing import Callable

import numpy as np
import pandas as pd

from .config import MIN_PLAYER_GRASS_SCORE
from .corrections import DefensiveLineSelection

TEAM_BGR = {"Azul": (237, 128, 47), "Rojo": (87, 87, 235), "Sin asignar": (160, 160, 160)}
OFFICIAL_BGR = (35, 35, 35)
BALL_BGR = (50, 200, 240)
def _manual_line_rows(rows: pd.DataFrame, selection: DefensiveLineSelection) -> pd.DataFrame:
    """Return only coach-selected defenders, preserving the chosen order."""

    if rows.empty or not selection.visible:
        return rows.iloc[0:0].copy()
    identity = "internal_id" if "internal_id" in rows else "track_id"
    selected: list[pd.Series] = []
    for order, internal_id in enumerate(selection.track_ids):
        candidates = rows[
            pd.to_numeric(rows[identity], errors="coerce").eq(int(internal_id))
            & rows.get("status", pd.Series("visible", index=rows.index)).isin(["visible", "interpolated"])
        ]
        if candidates.empty:
            continue
        row = candidates.sort_values("confidence", ascending=False).iloc[0].copy()
        row["defensive_order"] = order
        row["defensive_label"] = selection.order_labels[order]
        selected.append(row)
    return pd.DataFrame(selected).sort_values("defensive_order") if selected else rows.iloc[0:0].copy()


def _bgr(team: str, role: str) -> tuple[int, int, int]:
    if role == "Balón":
        return BALL_BGR
    if role in {"Arbitro", "Linier"}:
        return OFFICIAL_BGR
    return TEAM_BGR.get(team, TEAM_BGR["Sin asignar"])


def _label(row: pd.Series) -> str:
    role = str(row.get("role", "Jugador"))
    if role == "Jugador":
        value = row.get("slot_number")
        if pd.notna(value):
            prefix = "~" if str(row.get("status", "visible")) == "interpolated" else ""
            position = str(row.get("tactical_position", "Sin asignar"))
            internal = int(row.get("internal_id", row.get("track_id", 0)))
            return f"{prefix}{int(value)} {position} ID{internal}"
        return "?"
    if role == "Arbitro":
        return "A"
    if role == "Linier":
        return "L"
    return "●"


def _draw_legend(frame: np.ndarray) -> None:
    import cv2

    entries = [("Azul", TEAM_BGR["Azul"]), ("Rojo", TEAM_BGR["Rojo"]), ("Arbitro", OFFICIAL_BGR), ("Balon", BALL_BGR)]
    x = 18
    for label, color in entries:
        cv2.rectangle(frame, (x, 48), (x + 16, 64), color, -1)
        cv2.putText(frame, label, (x + 22, 63), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2, cv2.LINE_AA)
        x += 105


def _draw_mini_map(
    frame: np.ndarray,
    rows: pd.DataFrame,
    defensive_lines: list[DefensiveLineSelection],
    pitch_length_m: float,
    pitch_width_m: float,
) -> None:
    import cv2

    height, width = frame.shape[:2]
    map_width, map_height = min(360, width // 4), min(235, height // 3)
    left, top = width - map_width - 18, height - map_height - 38
    overlay = frame.copy()
    cv2.rectangle(overlay, (left, top), (left + map_width, top + map_height), (225, 239, 224), -1)
    cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)
    cv2.rectangle(frame, (left, top), (left + map_width, top + map_height), (40, 90, 55), 2)
    cv2.line(frame, (left + map_width // 2, top), (left + map_width // 2, top + map_height), (70, 120, 80), 1)
    for _, row in rows.iterrows():
        if str(row.get("role")) != "Jugador" or str(row.get("team")) not in {"Azul", "Rojo"}:
            continue
        x_m, y_m = float(row["x_m"]), float(row["y_m"])
        if not (0 <= x_m <= pitch_length_m and 0 <= y_m <= pitch_width_m):
            continue
        x = left + int(x_m / pitch_length_m * map_width)
        y = top + int(y_m / pitch_width_m * map_height)
        cv2.circle(frame, (x, y), 5, _bgr(str(row["team"]), "Jugador"), -1, cv2.LINE_AA)
    for selection in defensive_lines:
        members = _manual_line_rows(rows, selection)
        points = [
            (
                left + int(float(row.x_m) / pitch_length_m * map_width),
                top + int(float(row.y_m) / pitch_width_m * map_height),
            )
            for row in members.itertuples()
            if 0 <= float(row.x_m) <= pitch_length_m and 0 <= float(row.y_m) <= pitch_width_m
        ]
        if len(points) >= 2:
            cv2.polylines(frame, [np.asarray(points, dtype=np.int32)], False, _bgr(selection.team, "Jugador"), 3, cv2.LINE_AA)


def render_annotated_video(
    video_path: str | Path,
    tracks: pd.DataFrame,
    output_path: str | Path,
    fps: float,
    sample_stride: int = 2,
    calibrated: bool = False,
    max_frames: int | None = None,
    include_map: bool = False,
    defensive_lines: list[DefensiveLineSelection] | None = None,
    pitch_length_m: float = 105.0,
    pitch_width_m: float = 68.0,
    progress_callback: Callable[[float, str], None] | None = None,
) -> Path:
    """Render boxes, player numbers, connected lines and line gaps.

    Overlay rows are observed detections only. Missing players are never drawn
    as fake boxes, so this output stays faithful to the original footage.
    """

    try:
        import cv2
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("La salida de vídeo necesita opencv-python instalado.") from exc

    if tracks.empty:
        raise ValueError("No hay detecciones para dibujar en el vídeo.")
    source = tracks.copy()
    if "role" not in source.columns:
        source["role"] = "Jugador"
    player_mask = source["role"].eq("Jugador") & source["team"].isin(["Azul", "Rojo"])
    player_mask &= source["confidence"].ge(0.25)
    if "grass_score" in source:
        player_mask &= source["grass_score"].ge(MIN_PLAYER_GRASS_SCORE)
    if calibrated:
        player_mask &= source["x_m"].between(-1.5, pitch_length_m + 1.5) & source["y_m"].between(-1.5, pitch_width_m + 1.5)
    numbered_players = source[player_mask].copy()
    non_players = source[source["role"] != "Jugador"].copy()
    overlay_rows = pd.concat([numbered_players, non_players], ignore_index=True, sort=False)
    overlay_rows = overlay_rows.drop_duplicates(["frame", "track_id"], keep="first")
    by_frame = {int(frame): group for frame, group in overlay_rows.groupby("frame", sort=True)}
    known_frames = sorted(by_frame)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"No se pudo abrir el vídeo: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    video_fps = float(cap.get(cv2.CAP_PROP_FPS) or fps or 25.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if max_frames is not None and max_frames > 0:
        total = min(total, int(max_frames))
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    intermediate = output.with_name(f"{output.stem}.rendering.mp4")
    writer = cv2.VideoWriter(str(intermediate), cv2.VideoWriter_fourcc(*"mp4v"), video_fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("No se pudo crear el vídeo de salida. Comprueba la carpeta de destino.")

    cursor = 0
    last_frame_rows = pd.DataFrame()
    last_known_frame: int | None = None
    max_hold_frames = max(1, int(sample_stride) - 1)
    frame_index = 0
    try:
        while frame_index < total:
            ok, frame = cap.read()
            if not ok:
                break
            while cursor + 1 < len(known_frames) and known_frames[cursor + 1] <= frame_index:
                cursor += 1
            if known_frames and known_frames[cursor] <= frame_index:
                last_frame_rows = by_frame[known_frames[cursor]]
                last_known_frame = known_frames[cursor]
            current = last_frame_rows if last_known_frame is not None and frame_index - last_known_frame <= max_hold_frames else pd.DataFrame()
            if not current.empty:
                _draw_legend(frame)
                # Draw only defensive lines explicitly selected by the coach.
                for line_index, selection in enumerate(defensive_lines or []):
                    members = _manual_line_rows(current, selection)
                    points = [
                        (int(float(row.x_px)), int(float(row.y_px)))
                        for row in members.itertuples()
                        if pd.notna(row.x_px) and pd.notna(row.y_px)
                    ]
                    if len(points) >= 2:
                        cv2.polylines(frame, [np.asarray(points, dtype=np.int32)], False, _bgr(selection.team, "Jugador"), 4, cv2.LINE_AA)
                    cv2.putText(frame, f"{selection.team} · defensa manual", (20, 35 + line_index * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, _bgr(selection.team, "Jugador"), 2, cv2.LINE_AA)
                    if calibrated and len(members) >= 2:
                        values = members[["x_m", "y_m"]].to_numpy(float)
                        distances = np.hypot(np.diff(values[:, 0]), np.diff(values[:, 1]))
                        label = "Distancia estimada " + " / ".join(f"{value:.1f} m" for value in distances)
                        cv2.putText(frame, label, (20, height - 70 - line_index * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, _bgr(selection.team, "Jugador"), 2, cv2.LINE_AA)

                for _, row in current.iterrows():
                    if pd.isna(row.get("x1_px")) or pd.isna(row.get("y1_px")):
                        continue
                    x1, y1, x2, y2 = [int(float(row[column])) for column in ("x1_px", "y1_px", "x2_px", "y2_px")]
                    role = str(row.get("role", "Jugador"))
                    color = _bgr(str(row.get("team", "Sin asignar")), role)
                    estimated = str(row.get("status", "visible")) == "interpolated"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1 if estimated else 2, cv2.LINE_AA)
                    label = _label(row)
                    cv2.putText(frame, label, (x1, max(22, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)
                    if role == "Jugador":
                        cv2.circle(frame, (int(float(row["x_px"])), int(float(row["y_px"]))), 5, color, -1, cv2.LINE_AA)
                if include_map and calibrated:
                    _draw_mini_map(
                        frame,
                        current,
                        defensive_lines or [],
                        pitch_length_m,
                        pitch_width_m,
                    )

            footer = "Fútbol 2D · decisiones tácticas manuales" + (" · coordenadas no métricas" if not calibrated else "")
            cv2.putText(frame, footer, (20, height - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, footer, (20, height - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (30, 30, 30), 1, cv2.LINE_AA)
            writer.write(frame)
            frame_index += 1
            if progress_callback and (frame_index == 1 or frame_index % 30 == 0):
                progress_callback(min(frame_index / max(total, 1), 1.0), f"Renderizando vídeo {frame_index}/{total}")
    finally:
        cap.release()
        writer.release()
    if progress_callback:
        progress_callback(0.98, "Convirtiendo a H.264 y recuperando el audio")
    try:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        command = [
            ffmpeg, "-y", "-i", str(intermediate), "-i", str(video_path),
            "-map", "0:v:0", "-map", "1:a:0?",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
            "-shortest", "-movflags", "+faststart", str(output),
        ]
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr[-1200:])
        intermediate.unlink(missing_ok=True)
    except (ImportError, RuntimeError, OSError):
        # Keep a usable file even when the optional browser-compatible
        # transcode is unavailable.
        if output.exists():
            output.unlink()
        intermediate.replace(output)
    if progress_callback:
        progress_callback(1.0, "Vídeo anotado terminado")
    return output
