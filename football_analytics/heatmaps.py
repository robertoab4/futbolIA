"""Validated heatmap filtering and PNG/data export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from .geometry import PITCH_LENGTH_M, PITCH_WIDTH_M


def valid_heatmap_positions(
    tracks: pd.DataFrame,
    calibrated: bool,
    track_id: int | None = None,
    team: str | None = None,
    tactical_role: str | None = None,
    start_s: float | None = None,
    end_s: float | None = None,
    minimum_confidence: float = 0.25,
) -> pd.DataFrame:
    if not calibrated:
        raise ValueError("Los mapas de calor métricos requieren una calibración válida.")
    source = tracks.copy()
    source = source[source["role"].eq("Jugador") & source["confidence"].ge(minimum_confidence)]
    if "status" in source:
        source = source[source["status"].isin(["visible", "interpolated"])]
    if "inferred" in source:
        source = source[~source["inferred"].fillna(False)]
    if track_id is not None:
        source = source[source["track_id"].eq(int(track_id))]
    if team is not None:
        source = source[source["team"].eq(team)]
    if tactical_role is not None and "tactical_role" in source:
        source = source[source["tactical_role"].eq(tactical_role)]
    if start_s is not None:
        source = source[source["time_s"].ge(float(start_s))]
    if end_s is not None:
        source = source[source["time_s"].le(float(end_s))]
    return source[source["x_m"].between(0, PITCH_LENGTH_M) & source["y_m"].between(0, PITCH_WIDTH_M)].copy()


def visible_time_s(positions: pd.DataFrame) -> float:
    if positions.empty:
        return 0.0
    times = np.sort(positions["time_s"].dropna().unique().astype(float))
    if len(times) < 2:
        return 0.0
    step = float(np.median(np.diff(times)))
    return max(step * len(times), 0.0)


def heatmap_matrix(
    positions: pd.DataFrame,
    bins_x: int = 63,
    bins_y: int = 41,
    normalize_by_visible_time: bool = False,
) -> np.ndarray:
    if positions.empty:
        return np.zeros((bins_y, bins_x), dtype=float)
    matrix, _, _ = np.histogram2d(
        positions["x_m"].to_numpy(float),
        positions["y_m"].to_numpy(float),
        bins=(bins_x, bins_y),
        range=((0, PITCH_LENGTH_M), (0, PITCH_WIDTH_M)),
    )
    matrix = matrix.T
    if normalize_by_visible_time:
        duration = visible_time_s(positions)
        if duration > 0:
            matrix = matrix / duration
    return matrix


def export_heatmap_png(
    positions: pd.DataFrame,
    output_path: str | Path,
    normalize_by_visible_time: bool = False,
) -> Path:
    matrix = heatmap_matrix(positions, normalize_by_visible_time=normalize_by_visible_time)
    peak = float(matrix.max())
    display = matrix / peak if peak else matrix
    small = Image.fromarray(np.uint8(np.clip(display, 0, 1) * 255), mode="L")
    heat = small.resize((1050, 680), Image.Resampling.BICUBIC)
    alpha = heat.point(lambda value: int(value * 0.72))
    color = Image.new("RGBA", heat.size, (235, 87, 87, 0))
    color.putalpha(alpha)
    pitch = Image.new("RGBA", heat.size, (226, 241, 224, 255))
    pitch.alpha_composite(color)
    draw = ImageDraw.Draw(pitch)
    draw.rectangle((1, 1, 1048, 678), outline=(41, 90, 57, 255), width=4)
    draw.line((525, 0, 525, 680), fill=(70, 118, 80, 255), width=3)
    draw.ellipse((433, 248, 617, 432), outline=(70, 118, 80, 255), width=3)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    pitch.convert("RGB").save(target, format="PNG")
    return target
