"""Calibrated distance measurements for players, lines and pitch boundaries."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .geometry import PITCH_LENGTH_M, PITCH_WIDTH_M


@dataclass(frozen=True)
class Measurement:
    kind: str
    label: str
    distance_m: float
    point_a: tuple[float, float]
    point_b: tuple[float, float]
    estimated: bool = True


def euclidean_distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return float(math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1])))


def player_to_player(row_a: pd.Series, row_b: pd.Series, calibrated: bool) -> Measurement:
    if not calibrated:
        raise ValueError("La distancia solo está disponible con una calibración válida.")
    a = (float(row_a["x_m"]), float(row_a["y_m"]))
    b = (float(row_b["x_m"]), float(row_b["y_m"]))
    return Measurement("player-player", "Distancia estimada entre jugadores", euclidean_distance(a, b), a, b)


def player_to_boundary(
    row: pd.Series,
    boundary: str,
    calibrated: bool,
    pitch_length_m: float = PITCH_LENGTH_M,
    pitch_width_m: float = PITCH_WIDTH_M,
) -> Measurement:
    if not calibrated:
        raise ValueError("La distancia solo está disponible con una calibración válida.")
    a = (float(row["x_m"]), float(row["y_m"]))
    targets = {
        "goal_left": (0.0, float(np.clip(a[1], 0.0, pitch_width_m))),
        "goal_right": (float(pitch_length_m), float(np.clip(a[1], 0.0, pitch_width_m))),
        "touchline_top": (float(np.clip(a[0], 0.0, pitch_length_m)), 0.0),
        "touchline_bottom": (float(np.clip(a[0], 0.0, pitch_length_m)), float(pitch_width_m)),
    }
    if boundary not in targets:
        raise ValueError(f"Línea de campo desconocida: {boundary}")
    b = targets[boundary]
    return Measurement("player-boundary", "Distancia estimada a línea de campo", euclidean_distance(a, b), a, b)


def line_to_line(rows_a: pd.DataFrame, rows_b: pd.DataFrame, calibrated: bool) -> Measurement:
    if not calibrated:
        raise ValueError("La distancia solo está disponible con una calibración válida.")
    if rows_a.empty or rows_b.empty:
        raise ValueError("Faltan jugadores válidos en una de las líneas.")
    # Median is robust to one player making a temporary forward run.
    a = (float(rows_a["x_m"].median()), float(rows_a["y_m"].median()))
    b = (float(rows_b["x_m"].median()), float(rows_b["y_m"].median()))
    return Measurement("line-line", "Distancia estimada entre medianas de líneas", euclidean_distance(a, b), a, b)


def player_to_point(row: pd.Series, point: tuple[float, float], calibrated: bool) -> Measurement:
    if not calibrated:
        raise ValueError("La distancia solo está disponible con una calibración válida.")
    a = (float(row["x_m"]), float(row["y_m"]))
    b = (float(point[0]), float(point[1]))
    return Measurement("player-point", "Distancia estimada a punto manual", euclidean_distance(a, b), a, b)


def build_quick_measurements(
    tracks: pd.DataFrame,
    calibrated: bool,
    interval_frames: int = 1,
    pitch_length_m: float = PITCH_LENGTH_M,
    pitch_width_m: float = PITCH_WIDTH_M,
) -> pd.DataFrame:
    """Export geometry-only team dimensions for every sampled frame.

    Tactical lines are intentionally absent: defensive-line metrics are built
    exclusively from the coach's saved manual selection.
    """

    columns = ["frame", "time_s", "team", "metric", "distance_estimated_m", "method"]
    if not calibrated or tracks.empty:
        return pd.DataFrame(columns=columns)
    rows: list[dict[str, object]] = []
    frames = sorted(int(value) for value in tracks["frame"].unique())[::max(1, int(interval_frames))]
    for frame in frames:
        frame_rows = tracks[tracks["frame"].eq(frame)]
        if frame_rows.empty:
            continue
        time_s = float(frame_rows["time_s"].iloc[0])
        for team in ("Azul", "Rojo"):
            players = frame_rows[
                frame_rows["role"].eq("Jugador")
                & frame_rows["team"].eq(team)
                & frame_rows.get("status", "visible").eq("visible")
                & frame_rows["x_m"].between(0.0, float(pitch_length_m))
                & frame_rows["y_m"].between(0.0, float(pitch_width_m))
            ]
            if "coordinate_valid" in players:
                players = players[players["coordinate_valid"].fillna(False)]
            if len(players) >= 2:
                values = {
                    "anchura_equipo": float(players["y_m"].max() - players["y_m"].min()),
                    "longitud_equipo": float(players["x_m"].max() - players["x_m"].min()),
                }
                for metric, value in values.items():
                    if pd.notna(value):
                        rows.append({
                            "frame": frame,
                            "time_s": time_s,
                            "team": team,
                            "metric": metric,
                            "distance_estimated_m": round(float(value), 3),
                            "method": "coordenadas válidas del campo; sin inferencia táctica",
                        })
    return pd.DataFrame(rows, columns=columns)
