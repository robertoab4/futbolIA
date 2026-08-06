"""Manual defensive-line selection, snapshots and calibrated metrics."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd

from .corrections import DefensiveLineSelection
from .trajectory import attack_direction_at_time, valid_tactical_positions


METRIC_COLUMNS = [
    "frame",
    "time_s",
    "team",
    "metric",
    "value_m",
    "estimated",
    "anomaly",
    "method",
]


def validate_defensive_selection(
    selection: DefensiveLineSelection,
    available_ids: set[int] | None = None,
) -> None:
    selection.validate()
    if available_ids is not None:
        missing = [value for value in selection.track_ids if int(value) not in available_ids]
        if missing:
            raise ValueError(f"Los jugadores {missing} no existen en los tracks del partido.")


def _row_for_identity(
    tracks: pd.DataFrame,
    target_frame: int,
    internal_id: int,
    max_estimation_frames: int,
) -> pd.Series | None:
    id_column = "internal_id" if "internal_id" in tracks else "track_id"
    source = tracks[pd.to_numeric(tracks[id_column], errors="coerce").eq(int(internal_id))].copy()
    if source.empty:
        return None
    exact = source[source["frame"].astype(int).eq(int(target_frame))]
    exact = valid_tactical_positions(exact, minimum_confidence=0.0, include_estimated=True)
    if not exact.empty:
        return exact.sort_values("confidence", ascending=False).iloc[0].copy()
    previous = source[source["frame"].astype(int).lt(int(target_frame))].sort_values("frame")
    if previous.empty:
        return None
    last = previous.iloc[-1].copy()
    gap = int(target_frame) - int(last["frame"])
    if gap <= 0 or gap > int(max_estimation_frames):
        return None
    # Constant-velocity extrapolation is bounded to a few sampled frames. It
    # is intentionally conservative and visually marked as estimated.
    if len(previous) >= 2:
        before = previous.iloc[-2]
        frame_delta = max(int(last["frame"]) - int(before["frame"]), 1)
        ratio = gap / frame_delta
        for column in ("x_m", "y_m", "x_px", "y_px", "x1_px", "y1_px", "x2_px", "y2_px"):
            if column in last and pd.notna(last.get(column)) and pd.notna(before.get(column)):
                last[column] = float(last[column]) + (float(last[column]) - float(before[column])) * ratio
    last["frame"] = int(target_frame)
    if "time_s" in tracks:
        times = tracks.loc[tracks["frame"].astype(int).eq(int(target_frame)), "time_s"]
        if not times.empty:
            last["time_s"] = float(times.iloc[0])
    last["status"] = "interpolated"
    last["inferred"] = True
    last["coordinate_state"] = "estimated"
    last["confidence"] = float(last.get("confidence", 0.0)) * max(0.2, 1.0 - gap / (max_estimation_frames + 1))
    return last


def defensive_line_snapshot(
    tracks: pd.DataFrame,
    selection: DefensiveLineSelection,
    time_s: float | None = None,
    frame: int | None = None,
) -> pd.DataFrame:
    """Return selected defenders in the coach-defined order at one instant."""

    columns = list(tracks.columns) + ["defensive_order", "defensive_label"]
    if tracks.empty:
        return pd.DataFrame(columns=list(dict.fromkeys(columns)))
    validate_defensive_selection(selection)
    if frame is None:
        if time_s is None:
            frame = int(tracks["frame"].min())
        else:
            index = (tracks["time_s"].astype(float) - float(time_s)).abs().idxmin()
            frame = int(tracks.loc[index, "frame"])
    rows: list[pd.Series] = []
    for order, (internal_id, label) in enumerate(zip(selection.track_ids, selection.order_labels), start=1):
        row = _row_for_identity(tracks, int(frame), int(internal_id), selection.max_estimation_frames)
        if row is None:
            continue
        row["defensive_order"] = order
        row["defensive_label"] = label
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=list(dict.fromkeys(columns)))
    return pd.DataFrame(rows).sort_values("defensive_order").reset_index(drop=True)


def _point_to_line_distance(point: np.ndarray, others: np.ndarray) -> float:
    if len(others) < 2:
        return float("nan")
    # Fit depth x as a function of lateral coordinate y. This is the tactical
    # line coaches describe, and it is robust when the pitch is viewed obliquely.
    design = np.column_stack([others[:, 1], np.ones(len(others))])
    slope, intercept = np.linalg.lstsq(design, others[:, 0], rcond=None)[0]
    return float(abs(point[0] - slope * point[1] - intercept) / np.sqrt(1.0 + slope * slope))


def defensive_snapshot_metrics(
    snapshot: pd.DataFrame,
    selection: DefensiveLineSelection,
    calibrated: bool,
    pitch_length_m: float = 105.0,
    pitch_width_m: float = 68.0,
    attack_direction: str = "+x",
) -> pd.DataFrame:
    """Calculate coach-facing metrics from one ordered defensive snapshot."""

    if not calibrated or snapshot.empty:
        return pd.DataFrame(columns=METRIC_COLUMNS)
    valid = snapshot[
        pd.to_numeric(snapshot["x_m"], errors="coerce").between(0.0, float(pitch_length_m))
        & pd.to_numeric(snapshot["y_m"], errors="coerce").between(0.0, float(pitch_width_m))
    ].sort_values("defensive_order")
    if len(valid) < 2:
        return pd.DataFrame(columns=METRIC_COLUMNS)
    frame = int(valid["frame"].iloc[0])
    time_s = float(valid.get("time_s", pd.Series([0.0])).iloc[0])
    estimated = bool(valid.get("status", pd.Series(index=valid.index, dtype=object)).eq("interpolated").any())
    points = valid[["x_m", "y_m"]].to_numpy(float)
    labels = valid["defensive_label"].astype(str).tolist()
    rows: list[dict[str, object]] = []

    def add(metric: str, value: float, anomaly: bool = False, method: str = "coordenadas del campo") -> None:
        rows.append({
            "frame": frame,
            "time_s": time_s,
            "team": selection.team,
            "metric": metric,
            "value_m": round(float(value), 3),
            "estimated": estimated,
            "anomaly": bool(anomaly),
            "method": method,
        })

    for index in range(len(points) - 1):
        distance = float(np.linalg.norm(points[index + 1] - points[index]))
        add(
            f"{labels[index]} → {labels[index + 1]}",
            distance,
            anomaly=distance > float(selection.large_gap_m),
        )
    add("Anchura total de la defensa", float(points[:, 1].max() - points[:, 1].min()))
    own_goal_x = 0.0 if attack_direction == "+x" else float(pitch_length_m)
    add("Altura media respecto a portería propia", float(np.abs(points[:, 0] - own_goal_x).mean()))
    add("Diferencia entre defensor más adelantado y retrasado", float(points[:, 0].max() - points[:, 0].min()))
    for index, label in enumerate(labels):
        others = np.delete(points, index, axis=0)
        deviation = _point_to_line_distance(points[index], others)
        if np.isfinite(deviation):
            add(f"Desviación de {label}", deviation, method="distancia perpendicular al ajuste lineal de sus compañeros")
    return pd.DataFrame(rows, columns=METRIC_COLUMNS)


def build_defensive_line_metrics(
    tracks: pd.DataFrame,
    selection: DefensiveLineSelection | None,
    calibrated: bool,
    pitch_length_m: float = 105.0,
    pitch_width_m: float = 68.0,
    base_attack_direction: str = "+x",
    halftime_s: float | None = None,
    switch_ends_at_halftime: bool = False,
    start_s: float | None = None,
    end_s: float | None = None,
) -> pd.DataFrame:
    """Build instantaneous metrics for every sampled frame in an interval."""

    if selection is None or not selection.visible or tracks.empty or not calibrated:
        return pd.DataFrame(columns=METRIC_COLUMNS)
    validate_defensive_selection(selection)
    source = tracks
    if start_s is not None:
        source = source[source["time_s"].astype(float).ge(float(start_s))]
    if end_s is not None:
        source = source[source["time_s"].astype(float).le(float(end_s))]
    rows: list[pd.DataFrame] = []
    for frame in sorted(int(value) for value in source["frame"].unique()):
        snapshot = defensive_line_snapshot(tracks, selection, frame=frame)
        if snapshot.empty:
            continue
        time_s = float(snapshot.get("time_s", pd.Series([0.0])).iloc[0])
        direction = attack_direction_at_time(
            base_attack_direction,
            time_s,
            halftime_s,
            switch_ends_at_halftime,
        )
        metrics = defensive_snapshot_metrics(
            snapshot,
            selection,
            calibrated=True,
            pitch_length_m=pitch_length_m,
            pitch_width_m=pitch_width_m,
            attack_direction=direction,
        )
        if not metrics.empty:
            rows.append(metrics)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=METRIC_COLUMNS)


def defensive_interval_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    """Mean, minimum and maximum values for a selected time interval."""

    columns = ["team", "metric", "mean_m", "min_m", "max_m", "samples", "anomalies"]
    if metrics.empty:
        return pd.DataFrame(columns=columns)
    summary = (
        metrics.groupby(["team", "metric"], as_index=False)
        .agg(
            mean_m=("value_m", "mean"),
            min_m=("value_m", "min"),
            max_m=("value_m", "max"),
            samples=("value_m", "size"),
            anomalies=("anomaly", "sum"),
        )
    )
    for column in ("mean_m", "min_m", "max_m"):
        summary[column] = summary[column].round(2)
    return summary[columns]


def selections_as_records(selections: list[DefensiveLineSelection]) -> list[dict[str, object]]:
    return [asdict(selection) for selection in selections]
