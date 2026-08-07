"""Movement, heatmap and tactical metrics from tracked pitch coordinates."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from .geometry import PITCH_LENGTH_M, PITCH_WIDTH_M, zone_name


def _safe_distance(
    group: pd.DataFrame,
    pitch_length_m: float = PITCH_LENGTH_M,
    pitch_width_m: float = PITCH_WIDTH_M,
) -> tuple[float, float]:
    if len(group) < 2:
        return 0.0, 0.0
    ordered = group.sort_values("frame")
    if "status" in ordered:
        ordered = ordered[ordered["status"].isin(["visible", "interpolated"])]
    ordered = ordered[
        ordered["x_m"].between(0.0, float(pitch_length_m))
        & ordered["y_m"].between(0.0, float(pitch_width_m))
    ]
    if "coordinate_valid" in ordered:
        ordered = ordered[ordered["coordinate_valid"].fillna(False)]
    if len(ordered) < 2:
        return 0.0, 0.0
    dx = ordered["x_m"].to_numpy(dtype=float)
    dy = ordered["y_m"].to_numpy(dtype=float)
    dt = ordered["time_s"].to_numpy(dtype=float)
    step_distance = np.hypot(np.diff(dx), np.diff(dy))
    elapsed = np.diff(dt)
    speed_ms = np.divide(
        step_distance,
        elapsed,
        out=np.full_like(step_distance, np.inf),
        where=elapsed > 0,
    )
    valid = (elapsed > 0) & (elapsed <= 1.0) & np.isfinite(speed_ms) & (speed_ms <= 12.0)
    if "track_id" in ordered:
        ids = ordered["track_id"].to_numpy()
        same_tracker = ids[1:] == ids[:-1]
        # A new ByteTrack fragment may inherit the same logical player only
        # when it starts close to the preceding observation.
        valid &= same_tracker | (step_distance <= 3.0)
    distance = float(step_distance[valid].sum())
    if not np.any(valid):
        return distance, 0.0
    speed_kmh = speed_ms[valid] * 3.6
    speed_kmh = speed_kmh[np.isfinite(speed_kmh)]
    speed_kmh = speed_kmh[(speed_kmh >= 0) & (speed_kmh <= 43.2)]
    return distance, float(speed_kmh.max()) if len(speed_kmh) else 0.0


def build_player_summary(
    tracks: pd.DataFrame,
    fps: float,
    calibrated: bool,
    pitch_length_m: float = PITCH_LENGTH_M,
    pitch_width_m: float = PITCH_WIDTH_M,
) -> pd.DataFrame:
    columns = [
        "track_id", "internal_ids", "slot_number", "tactical_role", "tactical_position", "team",
        "observations", "interpolated_observations", "visible_time_s", "distance_m",
        "max_speed_kmh", "mean_x_m", "mean_y_m", "dominant_zone", "coverage_pct",
    ]
    if tracks.empty:
        return pd.DataFrame(columns=columns)

    if "role" in tracks.columns:
        tracks = tracks[tracks["role"] == "Jugador"].copy()
    if tracks.empty:
        return pd.DataFrame(columns=columns)

    results: list[dict[str, object]] = []
    if "internal_id" in tracks and tracks["internal_id"].notna().any():
        identity_column = "internal_id"
    elif "slot_number" in tracks and tracks["slot_number"].notna().any():
        identity_column = "slot_number"
    else:
        identity_column = "track_id"
    group_columns = ["team", identity_column]
    for keys, group in tracks.groupby(group_columns, sort=True):
        team, logical_value = keys
        track_ids = sorted(int(value) for value in group["track_id"].dropna().unique())
        track_id = track_ids[0] if track_ids else int(logical_value)
        slot_source = group.get("slot_number", pd.Series(index=group.index, dtype=float))
        slot_values = pd.to_numeric(slot_source, errors="coerce").dropna()
        slot_number = int(slot_values.mode().iloc[0]) if not slot_values.empty else None
        distance, max_speed = _safe_distance(group, pitch_length_m, pitch_width_m)
        if not calibrated:
            distance = float("nan")
            max_speed = float("nan")
        counts = Counter(
            zone_name(x, y, pitch_length_m, pitch_width_m)
            for x, y in zip(group["x_m"], group["y_m"])
            if np.isfinite([x, y]).all()
        )
        dominant_zone = counts.most_common(1)[0][0] if counts else "Sin datos"
        unique_cells = len(
            {
                (
                    int(np.clip(x / float(pitch_length_m) * 12, 0, 11)),
                    int(np.clip(y / float(pitch_width_m) * 8, 0, 7)),
                )
                for x, y in zip(group["x_m"], group["y_m"])
                if np.isfinite([x, y]).all()
            }
        )
        visible = group[group.get("status", "visible").eq("visible")] if "status" in group else group
        interpolated_count = int(group.get("status", pd.Series(index=group.index, dtype=object)).eq("interpolated").sum()) if "status" in group else 0
        tactical_roles = group.get("tactical_role", pd.Series(index=group.index, dtype=object)).dropna()
        tactical_role = str(tactical_roles.mode().iloc[0]) if not tactical_roles.empty else "Desconocido"
        tactical_positions = group.get("tactical_position", pd.Series(index=group.index, dtype=object)).dropna()
        tactical_position = str(tactical_positions.mode().iloc[0]) if not tactical_positions.empty else "Sin asignar"
        results.append(
            {
                "track_id": int(track_id),
                "internal_ids": ",".join(str(value) for value in track_ids),
                "slot_number": slot_number,
                "tactical_role": tactical_role,
                "tactical_position": tactical_position,
                "team": str(team),
                "observations": int(len(visible)),
                "interpolated_observations": interpolated_count,
                "visible_time_s": round(float(len(visible) / max(fps, 1.0)), 2),
                "distance_m": round(distance, 2),
                "max_speed_kmh": round(max_speed, 2),
                "mean_x_m": round(float(group["x_m"].mean()), 2),
                "mean_y_m": round(float(group["y_m"].mean()), 2),
                "dominant_zone": dominant_zone,
                "coverage_pct": round(unique_cells / 96 * 100, 2),
            }
        )
    result = pd.DataFrame(results, columns=columns)
    result.attrs["calibrated"] = calibrated
    return result
