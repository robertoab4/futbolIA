"""Validation and temporal stabilization of image-to-pitch trajectories."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TrajectoryConfig:
    pitch_length_m: float = 105.0
    pitch_width_m: float = 68.0
    field_margin_m: float = 1.5
    max_speed_m_s: float = 12.0
    max_jump_m: float = 8.0
    smoothing_window: int = 5
    max_interpolation_samples: int = 3


def foot_contact_from_box(box: tuple[float, float, float, float] | np.ndarray) -> tuple[float, float]:
    """Return the centre of the lower bounding-box edge (feet on the grass)."""

    x1, _y1, x2, y2 = [float(value) for value in box]
    return (x1 + x2) / 2.0, y2


def attack_direction_at_time(
    base_direction: str,
    time_s: float,
    halftime_s: float | None,
    switch_ends_at_halftime: bool,
) -> str:
    if (
        switch_ends_at_halftime
        and halftime_s is not None
        and float(halftime_s) > 0
        and float(time_s) >= float(halftime_s)
    ):
        return "-x" if base_direction == "+x" else "+x"
    return base_direction


def orient_x(x_m: float, direction: str, pitch_length_m: float) -> float:
    """Normalize an observation so the selected team attacks towards +x."""

    return float(x_m) if direction == "+x" else float(pitch_length_m) - float(x_m)


def _logical_group_columns(source: pd.DataFrame) -> list[str]:
    if "internal_id" in source and source["internal_id"].notna().any():
        return ["team", "internal_id"] if "team" in source else ["internal_id"]
    if "track_id" in source:
        return ["team", "track_id"] if "team" in source else ["track_id"]
    return []


def stabilize_trajectories(
    tracks: pd.DataFrame,
    calibrated: bool,
    calibration_quality: float,
    config: TrajectoryConfig | None = None,
) -> pd.DataFrame:
    """Reject impossible jumps, clamp valid coordinates and smooth short noise.

    Raw projected values are retained in ``x_m_raw`` / ``y_m_raw``. Invalid
    observations remain in the table for auditing but use ``status=invalid``
    and are excluded from tactical drawings, distances and heatmaps.
    """

    if tracks.empty:
        return tracks.copy()
    cfg = config or TrajectoryConfig()
    output = tracks.copy()
    for column in ("x_m", "y_m"):
        output[column] = pd.to_numeric(output[column], errors="coerce")
    if "x_m_raw" not in output:
        output["x_m_raw"] = output["x_m"]
    if "y_m_raw" not in output:
        output["y_m_raw"] = output["y_m"]
    if "status" not in output:
        output["status"] = "visible"
    output["coordinate_valid"] = np.isfinite(output["x_m"]) & np.isfinite(output["y_m"])
    if calibrated:
        output["coordinate_valid"] &= (
            output["x_m"].between(-cfg.field_margin_m, cfg.pitch_length_m + cfg.field_margin_m)
            & output["y_m"].between(-cfg.field_margin_m, cfg.pitch_width_m + cfg.field_margin_m)
        )
    output["coordinate_outlier"] = False
    confidence = output.get("confidence", pd.Series(0.0, index=output.index, dtype=float))
    output["coordinate_confidence"] = (
        pd.to_numeric(confidence, errors="coerce").fillna(0.0)
        * (float(calibration_quality) if calibrated else 0.0)
    )
    if "grass_score" in output:
        grass = pd.to_numeric(output["grass_score"], errors="coerce").fillna(0.5)
        output["coordinate_confidence"] *= np.clip(0.65 + grass * 0.35, 0.65, 1.0)

    groups = _logical_group_columns(output)
    iterable = output.groupby(groups, sort=False) if groups else [(None, output)]
    for _key, group in iterable:
        ordered = group.sort_values("frame")
        accepted: list[int] = []
        previous_index: int | None = None
        for index, row in ordered.iterrows():
            if not bool(output.at[index, "coordinate_valid"]):
                continue
            if previous_index is not None:
                previous = output.loc[previous_index]
                elapsed = float(row.get("time_s", 0.0)) - float(previous.get("time_s", 0.0))
                distance = float(np.hypot(
                    float(row["x_m"]) - float(previous["x_m"]),
                    float(row["y_m"]) - float(previous["y_m"]),
                ))
                allowed = max(cfg.max_jump_m, cfg.max_speed_m_s * max(elapsed, 0.0))
                if elapsed <= 0 or distance > allowed:
                    output.at[index, "coordinate_outlier"] = True
                    output.at[index, "coordinate_valid"] = False
                    output.at[index, "coordinate_confidence"] = 0.0
                    continue
            accepted.append(index)
            previous_index = index

        if not accepted:
            continue
        window = max(1, int(cfg.smoothing_window))
        raw_x = output.loc[accepted, "x_m"].astype(float)
        raw_y = output.loc[accepted, "y_m"].astype(float)
        smooth_x = raw_x.rolling(window, center=True, min_periods=1).median()
        smooth_y = raw_y.rolling(window, center=True, min_periods=1).median()
        if calibrated:
            smooth_x = smooth_x.clip(0.0, cfg.pitch_length_m)
            smooth_y = smooth_y.clip(0.0, cfg.pitch_width_m)
        output.loc[accepted, "x_m"] = smooth_x.to_numpy()
        output.loc[accepted, "y_m"] = smooth_y.to_numpy()

    invalid = ~output["coordinate_valid"]
    output.loc[invalid, "status"] = "invalid"
    output["coordinate_state"] = np.where(
        output["coordinate_outlier"],
        "outlier",
        np.where(output["coordinate_valid"], np.where(output["status"].eq("interpolated"), "estimated", "valid"), "invalid"),
    )
    output["coordinate_confidence"] = output["coordinate_confidence"].clip(0.0, 1.0)
    return output


def valid_tactical_positions(
    tracks: pd.DataFrame,
    minimum_confidence: float = 0.25,
    include_estimated: bool = True,
) -> pd.DataFrame:
    """Common filter used by the 2D view, line metrics and heatmaps."""

    if tracks.empty:
        return tracks.copy()
    output = tracks.copy()
    if "role" in output:
        output = output[output["role"].eq("Jugador")]
    confidence = output.get("confidence", pd.Series(0.0, index=output.index, dtype=float))
    output = output[pd.to_numeric(confidence, errors="coerce").fillna(0.0).ge(float(minimum_confidence))]
    if "coordinate_valid" in output:
        output = output[output["coordinate_valid"].fillna(False)]
    if "status" in output:
        allowed = ["visible", "interpolated"] if include_estimated else ["visible"]
        output = output[output["status"].isin(allowed)]
    return output.copy()
