"""Render coach-facing overlays back onto the original video."""

from __future__ import annotations

from pathlib import Path
import subprocess
from typing import Callable

import numpy as np
import pandas as pd

from .metrics import _one_dimensional_kmeans
from .config import MIN_PLAYER_GRASS_SCORE

TEAM_BGR = {"Azul": (237, 128, 47), "Rojo": (87, 87, 235), "Sin asignar": (160, 160, 160)}
OFFICIAL_BGR = (35, 35, 35)
BALL_BGR = (50, 200, 240)
LINE_NAMES = {
    3: ["DEF", "MED", "ATA"],
    4: ["DEF", "MED-DEF", "MED-ATA", "ATA"],
}


def _line_groups(rows: pd.DataFrame, num_lines: int) -> list[tuple[str, int, str, pd.DataFrame, float]]:
    if rows.empty:
        return []
    players = rows[rows["role"] == "Jugador"].copy()
    if "status" in players:
        players = players[players["status"].eq("visible")]
    players = players[players["team"].isin(["Azul", "Rojo", "Sin asignar"])]
    # Do not let people detected in the stands, advertising boards or the
    # bottom edge of a broadcast crop create tactical lines across the frame.
    players = players[
        players["x_m"].between(2.0, 103.0)
        & players["y_m"].between(3.0, 65.0)
        & players["confidence"].ge(0.25)
        & players.get("grass_score", pd.Series(1.0, index=players.index)).ge(MIN_PLAYER_GRASS_SCORE)
    ]
    groups: list[tuple[str, int, str, pd.DataFrame, float]] = []
    if "tactical_role" in players.columns:
        role_names = ["Defensa", "Centrocampista", "Delantero"]
        role_labels = {"Defensa": "DEF", "Centrocampista": "MED", "Delantero": "ATA"}
        for team, team_rows in players.groupby("team", sort=True):
            for line_index, tactical_role in enumerate(role_names):
                members = team_rows[team_rows["tactical_role"].eq(tactical_role)].sort_values("y_m")
                if len(members) >= 2:
                    groups.append((
                        str(team), line_index, role_labels[tactical_role],
                        members, float(members["x_m"].median()),
                    ))
        return groups
    labels = LINE_NAMES.get(num_lines, [f"L{index + 1}" for index in range(num_lines)])
    for team, group in players.groupby("team", sort=True):
        group = group.sort_values("confidence", ascending=False).drop_duplicates("track_id").head(11)
        if len(group) < num_lines:
            continue
        centers = _one_dimensional_kmeans(group["x_m"].to_numpy(dtype=float), k=num_lines)
        if len(centers) != num_lines:
            continue
        values = group["x_m"].to_numpy(dtype=float)
        assignments = np.argmin(np.abs(values[:, None] - centers[None, :]), axis=1)
        for line_index, center in enumerate(centers):
            members = group.iloc[np.where(assignments == line_index)[0]].sort_values("y_px")
            if len(members) >= 1:
                groups.append((str(team), line_index, labels[line_index], members, float(center)))
    return groups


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
            role = str(row.get("tactical_role", "Desconocido"))
            role_short = {"Portero": "POR", "Defensa": "DEF", "Centrocampista": "MED", "Delantero": "ATA"}.get(role, "?")
            internal = int(row.get("internal_id", row.get("track_id", 0)))
            return f"{prefix}{int(value)} {role_short} ID{internal}"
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


def _draw_mini_map(frame: np.ndarray, rows: pd.DataFrame) -> None:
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
        if not (0 <= x_m <= 105 and 0 <= y_m <= 68):
            continue
        x = left + int(x_m / 105 * map_width)
        y = top + int(y_m / 68 * map_height)
        cv2.circle(frame, (x, y), 5, _bgr(str(row["team"]), "Jugador"), -1, cv2.LINE_AA)


def render_annotated_video(
    video_path: str | Path,
    tracks: pd.DataFrame,
    output_path: str | Path,
    fps: float,
    sample_stride: int = 2,
    num_lines: int = 3,
    calibrated: bool = False,
    max_frames: int | None = None,
    include_map: bool = False,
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
        player_mask &= source["x_m"].between(-1.5, 106.5) & source["y_m"].between(-1.5, 69.5)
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
                # Draw tactical connections first so boxes and labels stay on top.
                for team, line_index, line_name, members, center_x in _line_groups(current, num_lines):
                    points = []
                    for _, row in members.iterrows():
                        if pd.isna(row.get("x_px")) or pd.isna(row.get("y_px")):
                            continue
                        points.append((int(float(row["x_px"])), int(float(row["y_px"]))))
                    if len(points) >= 2:
                        cv2.polylines(frame, [np.asarray(points, dtype=np.int32)], False, _bgr(team, "Jugador"), 4, cv2.LINE_AA)
                    cv2.putText(frame, f"{team} {line_name}", (20 + line_index * 135, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, _bgr(team, "Jugador"), 2, cv2.LINE_AA)

                if calibrated:
                    centers_by_team: dict[str, list[float]] = {}
                    for team, _, _, _, center_x in _line_groups(current, num_lines):
                        centers_by_team.setdefault(team, []).append(center_x)
                    for team, centers in centers_by_team.items():
                        centers = sorted(set(centers))
                        gaps = [centers[index + 1] - centers[index] for index in range(len(centers) - 1)]
                        if not gaps:
                            continue
                        label = f"{team} · Distancia estimada {'/'.join(f'{gap:.1f}m' for gap in gaps)}"
                        cv2.putText(frame, label, (20, height - 70 - 28 * list(centers_by_team).index(team)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, _bgr(team, "Jugador"), 2, cv2.LINE_AA)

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
                    _draw_mini_map(frame, current)

            footer = "Fútbol 2D · líneas y distancias estimadas" + (" · coordenadas normalizadas" if not calibrated else "")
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
