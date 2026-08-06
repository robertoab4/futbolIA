"""Movement, heatmap and tactical metrics from tracked pitch coordinates."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from .geometry import PITCH_LENGTH_M, PITCH_WIDTH_M, zone_name


def _one_dimensional_kmeans(values: np.ndarray, k: int = 3, iterations: int = 20) -> np.ndarray:
    """Tiny dependency-free 1D k-means used for approximate team line centres."""

    values = np.asarray(values, dtype=float)
    if len(values) < k:
        return np.array([], dtype=float)
    centers = np.quantile(values, np.linspace(0.1, 0.9, k))
    for _ in range(iterations):
        labels = np.argmin(np.abs(values[:, None] - centers[None, :]), axis=1)
        new_centers = np.array(
            [values[labels == index].mean() if np.any(labels == index) else centers[index] for index in range(k)]
        )
        if np.allclose(new_centers, centers):
            break
        centers = new_centers
    return np.sort(centers)


def _safe_distance(group: pd.DataFrame) -> tuple[float, float]:
    if len(group) < 2:
        return 0.0, 0.0
    ordered = group.sort_values("frame")
    if "status" in ordered:
        ordered = ordered[ordered["status"].isin(["visible", "interpolated"])]
    ordered = ordered[
        ordered["x_m"].between(0.0, PITCH_LENGTH_M)
        & ordered["y_m"].between(0.0, PITCH_WIDTH_M)
    ]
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


def build_player_summary(tracks: pd.DataFrame, fps: float, calibrated: bool) -> pd.DataFrame:
    columns = [
        "track_id", "internal_ids", "slot_number", "tactical_role", "team",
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
    logical_slots = "slot_number" in tracks and tracks["slot_number"].notna().any()
    group_columns = ["team", "slot_number"] if logical_slots else ["team", "track_id"]
    for keys, group in tracks.groupby(group_columns, sort=True):
        team, logical_value = keys
        track_ids = sorted(int(value) for value in group["track_id"].dropna().unique())
        track_id = track_ids[0] if track_ids else int(logical_value)
        slot_number = int(logical_value) if logical_slots else None
        distance, max_speed = _safe_distance(group)
        if not calibrated:
            distance = float("nan")
            max_speed = float("nan")
        counts = Counter(zone_name(x, y) for x, y in zip(group["x_m"], group["y_m"]))
        dominant_zone = counts.most_common(1)[0][0] if counts else "Sin datos"
        unique_cells = len(
            {(int(np.clip(x / PITCH_LENGTH_M * 12, 0, 11)), int(np.clip(y / PITCH_WIDTH_M * 8, 0, 7))) for x, y in zip(group["x_m"], group["y_m"])}
        )
        visible = group[group.get("status", "visible").eq("visible")] if "status" in group else group
        interpolated_count = int(group.get("status", pd.Series(index=group.index, dtype=object)).eq("interpolated").sum()) if "status" in group else 0
        tactical_roles = group.get("tactical_role", pd.Series(index=group.index, dtype=object)).dropna()
        tactical_role = str(tactical_roles.mode().iloc[0]) if not tactical_roles.empty else "Desconocido"
        results.append(
            {
                "track_id": int(track_id),
                "internal_ids": ",".join(str(value) for value in track_ids),
                "slot_number": slot_number,
                "tactical_role": tactical_role,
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


def build_heatmap(
    tracks: pd.DataFrame,
    track_id: int | None = None,
    bins_x: int = 42,
    bins_y: int = 27,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return heatmap counts as z, x edges and y edges."""

    if track_id is not None:
        source = tracks[tracks["track_id"] == track_id]
    else:
        source = tracks
    if source.empty:
        return np.zeros((bins_y, bins_x)), np.linspace(0, PITCH_LENGTH_M, bins_x + 1), np.linspace(0, PITCH_WIDTH_M, bins_y + 1)
    heatmap, x_edges, y_edges = np.histogram2d(
        source["x_m"].to_numpy(dtype=float),
        source["y_m"].to_numpy(dtype=float),
        bins=[bins_x, bins_y],
        range=[[0, PITCH_LENGTH_M], [0, PITCH_WIDTH_M]],
    )
    return heatmap.T, x_edges, y_edges


def build_line_metrics(tracks: pd.DataFrame, interval_s: float = 1.0, min_players: int = 6) -> pd.DataFrame:
    """Estimate line spacing and block width over time.

    This is a first-pass coach metric: players are clustered along the pitch
    length axis into three spatial groups. It is not a tactical phase detector.
    """

    columns = [
        "time_s", "team", "line_1_x_m", "line_2_x_m", "line_3_x_m",
        "distance_1_2_m", "distance_2_3_m", "block_width_m", "players",
    ]
    if tracks.empty:
        return pd.DataFrame(columns=columns)

    frame = tracks.copy()
    if "role" in frame.columns:
        frame = frame[frame["role"] == "Jugador"].copy()
    if frame.empty:
        return pd.DataFrame(columns=columns)
    frame["time_bucket"] = np.floor(frame["time_s"] / interval_s) * interval_s
    rows: list[dict[str, object]] = []
    for (bucket, team), group in frame.groupby(["time_bucket", "team"], sort=True):
        latest = group.sort_values("frame").drop_duplicates("track_id", keep="last")
        if len(latest) < min_players:
            continue
        centers = _one_dimensional_kmeans(latest["x_m"].to_numpy(), k=3)
        if len(centers) != 3:
            continue
        rows.append(
            {
                "time_s": round(float(bucket), 2),
                "team": str(team),
                "line_1_x_m": round(float(centers[0]), 2),
                "line_2_x_m": round(float(centers[1]), 2),
                "line_3_x_m": round(float(centers[2]), 2),
                "distance_1_2_m": round(float(centers[1] - centers[0]), 2),
                "distance_2_3_m": round(float(centers[2] - centers[1]), 2),
                "block_width_m": round(float(latest["y_m"].max() - latest["y_m"].min()), 2),
                "players": int(len(latest)),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def build_line_snapshot(
    tracks: pd.DataFrame,
    time_s: float,
    num_lines: int = 3,
    max_players_per_team: int = 11,
) -> pd.DataFrame:
    """Assign the players visible at one instant to connected pitch lines."""

    columns = ["team", "line_number", "line_name", "track_id", "x_m", "y_m", "confidence", "line_center_x_m"]
    if tracks.empty:
        return pd.DataFrame(columns=columns)
    source = tracks.copy()
    if "role" in source.columns:
        source = source[source["role"] == "Jugador"].copy()
    source = source[source["team"].isin(["Azul", "Rojo", "Sin asignar"])]
    if source.empty:
        return pd.DataFrame(columns=columns)
    if "confidence" not in source.columns:
        source["confidence"] = 1.0
    nearest_frame = source.loc[(source["time_s"] - float(time_s)).abs().idxmin(), "frame"]
    snapshot = source[source["frame"] == nearest_frame].sort_values("confidence", ascending=False).drop_duplicates("track_id")
    line_names = {
        3: ["Defensa", "Medio", "Ataque"],
        4: ["Defensa", "Medio defensivo", "Medio ofensivo", "Ataque"],
    }.get(int(num_lines), [f"Línea {index + 1}" for index in range(int(num_lines))])
    rows: list[dict[str, object]] = []
    for team, group in snapshot.groupby("team", sort=True):
        group = group.head(max_players_per_team).copy()
        if len(group) < num_lines:
            continue
        values = group["x_m"].to_numpy(dtype=float)
        centers = _one_dimensional_kmeans(values, k=num_lines)
        if len(centers) != num_lines:
            continue
        labels = np.argmin(np.abs(values[:, None] - centers[None, :]), axis=1)
        for line_index, center in enumerate(centers):
            members = group.iloc[np.where(labels == line_index)[0]].sort_values("y_m")
            for _, row in members.iterrows():
                rows.append(
                    {
                        "team": str(team),
                        "line_number": int(line_index + 1),
                        "line_name": line_names[line_index],
                        "track_id": int(row["track_id"]),
                        "x_m": float(row["x_m"]),
                        "y_m": float(row["y_m"]),
                        "confidence": float(row.get("confidence", 0.0)),
                        "line_center_x_m": float(center),
                    }
                )
    return pd.DataFrame(rows, columns=columns)
