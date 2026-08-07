"""Validated, configurable tactical heatmaps and PNG/data export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from .corrections import HeatmapSettings
from .trajectory import attack_direction_at_time, orient_x


def valid_heatmap_positions(
    tracks: pd.DataFrame,
    calibrated: bool,
    track_id: int | None = None,
    track_ids: list[int] | tuple[int, ...] | set[int] | None = None,
    team: str | None = None,
    tactical_role: str | None = None,
    tactical_position: str | None = None,
    start_s: float | None = None,
    end_s: float | None = None,
    minimum_confidence: float = 0.25,
    pitch_length_m: float = 105.0,
    pitch_width_m: float = 68.0,
    halftime_s: float | None = None,
    half: str = "all",
    orient_to_attack: bool = False,
    attack_blue: str = "+x",
    attack_red: str = "-x",
    switch_ends_at_halftime: bool = False,
) -> pd.DataFrame:
    """Return unique, valid observations suitable for a metric heatmap."""

    if not calibrated:
        raise ValueError("Los mapas de calor métricos requieren una calibración válida.")
    if tracks.empty:
        return tracks.copy()
    source = tracks.copy()
    role = source.get("role", pd.Series("Jugador", index=source.index))
    confidence = pd.to_numeric(
        source.get("confidence", pd.Series(0.0, index=source.index, dtype=float)),
        errors="coerce",
    ).fillna(0.0)
    source = source[role.eq("Jugador") & confidence.ge(float(minimum_confidence))]
    if "coordinate_valid" in source:
        source = source[source["coordinate_valid"].fillna(False)]
    if "coordinate_outlier" in source:
        source = source[~source["coordinate_outlier"].fillna(False)]
    if "status" in source:
        source = source[source["status"].isin(["visible", "interpolated"])]
    # Long fabricated trajectories are never present; short interpolation is
    # accepted only while coordinate confidence remains meaningful.
    if "status" in source and "coordinate_confidence" in source:
        source = source[
            ~source["status"].eq("interpolated")
            | source["coordinate_confidence"].ge(max(0.15, minimum_confidence * 0.5))
        ]
    id_column = "internal_id" if "internal_id" in source else "track_id"
    if track_id is not None:
        source = source[pd.to_numeric(source[id_column], errors="coerce").eq(int(track_id))]
    if track_ids is not None:
        wanted = {int(value) for value in track_ids}
        source = source[pd.to_numeric(source[id_column], errors="coerce").isin(wanted)]
    if team is not None:
        source = source[source["team"].eq(team)]
    if tactical_role is not None and "tactical_role" in source:
        source = source[source["tactical_role"].eq(tactical_role)]
    if tactical_position is not None and "tactical_position" in source:
        source = source[source["tactical_position"].eq(tactical_position)]
    if start_s is not None:
        source = source[source["time_s"].ge(float(start_s))]
    if end_s is not None:
        source = source[source["time_s"].le(float(end_s))]
    half = str(half).lower()
    if half in {"first", "second"}:
        if halftime_s is None or float(halftime_s) <= 0:
            raise ValueError("Indica el instante del descanso para filtrar por parte.")
        if half == "first":
            source = source[source["time_s"].lt(float(halftime_s))]
        else:
            source = source[source["time_s"].ge(float(halftime_s))]
    source = source[
        pd.to_numeric(source["x_m"], errors="coerce").between(0.0, float(pitch_length_m))
        & pd.to_numeric(source["y_m"], errors="coerce").between(0.0, float(pitch_width_m))
    ].copy()
    if source.empty:
        return source
    # One logical player contributes once per processed frame. This prevents
    # duplicate tracker boxes from creating artificial hotspots.
    source = source.sort_values("confidence", ascending=False).drop_duplicates(["frame", id_column])
    if orient_to_attack:
        oriented: list[float] = []
        for row in source.itertuples():
            base = attack_blue if str(row.team) == "Azul" else attack_red
            direction = attack_direction_at_time(
                base,
                float(row.time_s),
                halftime_s,
                switch_ends_at_halftime,
            )
            oriented.append(orient_x(float(row.x_m), direction, pitch_length_m))
        source["x_m_original"] = source["x_m"]
        source["x_m"] = oriented
    return source.sort_values(["time_s", id_column]).reset_index(drop=True)


def visible_time_s(positions: pd.DataFrame) -> float:
    if positions.empty:
        return 0.0
    times = np.sort(positions["time_s"].dropna().unique().astype(float))
    if len(times) < 2:
        return 0.0
    differences = np.diff(times)
    typical = float(np.median(differences[differences > 0])) if np.any(differences > 0) else 0.0
    # Do not count cuts or long absences as visible time.
    return float(typical + differences[differences <= max(typical * 2.5, 0.5)].sum())


def _gaussian_kernel(sigma: float) -> np.ndarray:
    if sigma <= 0:
        return np.asarray([1.0])
    radius = max(1, int(np.ceil(float(sigma) * 3.0)))
    x = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-(x * x) / (2.0 * sigma * sigma))
    return kernel / kernel.sum()


def _smooth(matrix: np.ndarray, sigma: float) -> np.ndarray:
    kernel = _gaussian_kernel(float(sigma))
    if len(kernel) == 1:
        return matrix.astype(float, copy=True)
    horizontal = np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="same"), 1, matrix)
    return np.apply_along_axis(lambda column: np.convolve(column, kernel, mode="same"), 0, horizontal)


def heatmap_matrix(
    positions: pd.DataFrame,
    bins_x: int = 84,
    bins_y: int = 54,
    normalize_by_visible_time: bool = False,
    normalization: str | None = None,
    smoothing_sigma: float = 1.8,
    pitch_length_m: float = 105.0,
    pitch_width_m: float = 68.0,
) -> np.ndarray:
    bins_x, bins_y = max(2, int(bins_x)), max(2, int(bins_y))
    if positions.empty:
        return np.zeros((bins_y, bins_x), dtype=float)
    matrix, _, _ = np.histogram2d(
        positions["x_m"].to_numpy(float),
        positions["y_m"].to_numpy(float),
        bins=(bins_x, bins_y),
        range=((0, float(pitch_length_m)), (0, float(pitch_width_m))),
    )
    matrix = _smooth(matrix.T, smoothing_sigma)
    mode = normalization or ("visible_time" if normalize_by_visible_time else "none")
    if mode == "visible_time":
        duration = visible_time_s(positions)
        if duration > 0:
            matrix = matrix / duration
    elif mode == "samples":
        total = float(matrix.sum())
        if total > 0:
            matrix = matrix / total
    elif mode != "none":
        raise ValueError(f"Normalización desconocida: {mode}")
    return matrix


def _colour_ramp(value: float) -> tuple[int, int, int]:
    stops = np.asarray([
        [36, 99, 235],
        [34, 197, 94],
        [250, 204, 21],
        [249, 115, 22],
        [220, 38, 38],
    ], dtype=float)
    scaled = float(np.clip(value, 0.0, 1.0)) * (len(stops) - 1)
    index = min(int(scaled), len(stops) - 2)
    ratio = scaled - index
    return tuple(int(round(v)) for v in (stops[index] * (1 - ratio) + stops[index + 1] * ratio))


def export_heatmap_png(
    positions: pd.DataFrame,
    output_path: str | Path,
    normalize_by_visible_time: bool = False,
    settings: HeatmapSettings | None = None,
    pitch_length_m: float = 105.0,
    pitch_width_m: float = 68.0,
) -> Path:
    cfg = settings or HeatmapSettings(
        normalization="visible_time" if normalize_by_visible_time else "none"
    )
    cfg.validate()
    matrix = heatmap_matrix(
        positions,
        bins_x=cfg.resolution_x,
        bins_y=cfg.resolution_y,
        normalization=cfg.normalization,
        smoothing_sigma=cfg.smoothing_sigma,
        pitch_length_m=pitch_length_m,
        pitch_width_m=pitch_width_m,
    )
    peak = float(matrix.max())
    display = matrix / peak if peak else matrix
    width = 1260
    height = max(560, int(round(width * float(pitch_width_m) / float(pitch_length_m))))
    small = Image.fromarray(np.uint8(np.clip(display, 0, 1) * 255), mode="L")
    density = small.resize((width, height), Image.Resampling.BICUBIC)
    rgba = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    pixels = np.asarray(density, dtype=np.uint8)
    colour_pixels = np.zeros((height, width, 4), dtype=np.uint8)
    flat_values = pixels.reshape(-1)
    unique = np.unique(flat_values)
    lookup = {int(value): _colour_ramp(float(value) / 255.0) for value in unique}
    rgb = np.asarray([lookup[int(value)] for value in flat_values], dtype=np.uint8).reshape(height, width, 3)
    colour_pixels[:, :, :3] = rgb
    colour_pixels[:, :, 3] = np.uint8(pixels.astype(float) * float(cfg.opacity))
    rgba = Image.fromarray(colour_pixels, mode="RGBA")
    pitch = Image.new("RGBA", (width, height), (224, 239, 222, 255))
    pitch.alpha_composite(rgba)
    draw = ImageDraw.Draw(pitch)
    line = (38, 91, 55, 255)
    draw.rectangle((2, 2, width - 3, height - 3), outline=line, width=5)
    draw.line((width // 2, 0, width // 2, height), fill=line, width=4)
    radius = int(round(9.15 / float(pitch_length_m) * width))
    draw.ellipse((width // 2 - radius, height // 2 - radius, width // 2 + radius, height // 2 + radius), outline=line, width=4)
    penalty_depth = int(round(16.5 / float(pitch_length_m) * width))
    penalty_top = int(round(13.84 / float(pitch_width_m) * height))
    penalty_bottom = int(round((float(pitch_width_m) - 13.84) / float(pitch_width_m) * height))
    draw.rectangle((0, penalty_top, penalty_depth, penalty_bottom), outline=line, width=4)
    draw.rectangle((width - penalty_depth, penalty_top, width - 1, penalty_bottom), outline=line, width=4)
    # Compact intensity legend that does not cover the pitch analysis.
    legend_width, legend_height = 260, 18
    legend_x, legend_y = width - legend_width - 20, height - 45
    for offset in range(legend_width):
        color = _colour_ramp(offset / max(legend_width - 1, 1))
        draw.line((legend_x + offset, legend_y, legend_x + offset, legend_y + legend_height), fill=(*color, 235))
    draw.text((legend_x, legend_y - 18), "Menor intensidad", fill=(20, 35, 25, 255))
    draw.text((legend_x + legend_width - 95, legend_y - 18), "Mayor intensidad", fill=(20, 35, 25, 255))
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    pitch.convert("RGB").save(target, format="PNG")
    return target
