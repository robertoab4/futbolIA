"""Tactical lines, ordering and role smoothing in pitch coordinates."""

from __future__ import annotations

import numpy as np
import pandas as pd

TACTICAL_ROLES = ("Defensa", "Centrocampista", "Delantero")


def nearest_frame(tracks: pd.DataFrame, time_s: float) -> int | None:
    if tracks.empty:
        return None
    index = (tracks["time_s"].astype(float) - float(time_s)).abs().idxmin()
    return int(tracks.loc[index, "frame"])


def lateral_order(rows: pd.DataFrame) -> pd.DataFrame:
    """Order left-to-right using field width, never image X."""

    if rows.empty:
        return rows.copy()
    return rows.sort_values(["y_m", "x_m", "slot_number"], na_position="last").copy()


def build_tactical_lines(
    tracks: pd.DataFrame,
    time_s: float,
    minimum_confidence: float = 0.25,
) -> pd.DataFrame:
    columns = [
        "frame", "time_s", "team", "tactical_role", "slot_number",
        "track_id", "x_m", "y_m", "confidence", "line_depth_m",
    ]
    frame = nearest_frame(tracks, time_s)
    if frame is None or "tactical_role" not in tracks:
        return pd.DataFrame(columns=columns)
    visible = tracks[
        tracks["frame"].eq(frame)
        & tracks["role"].eq("Jugador")
        & tracks["team"].isin(["Azul", "Rojo"])
        & tracks["tactical_role"].isin(TACTICAL_ROLES)
        & tracks["confidence"].ge(float(minimum_confidence))
        & tracks.get("status", "visible").eq("visible")
    ].copy()
    output: list[pd.DataFrame] = []
    for (_, _), group in visible.groupby(["team", "tactical_role"], sort=False):
        group = lateral_order(group.drop_duplicates("slot_number"))
        if len(group) < 2:
            continue
        group["line_depth_m"] = float(group["x_m"].median())
        output.append(group)
    if not output:
        return pd.DataFrame(columns=columns)
    return pd.concat(output, ignore_index=True)[columns]


def line_separations(lines: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "team", "defence_midfield_m", "midfield_attack_m",
        "defence_attack_m", "defensive_width_m", "team_length_m",
    ]
    rows: list[dict[str, object]] = []
    if lines.empty:
        return pd.DataFrame(columns=columns)
    for team, group in lines.groupby("team"):
        depths = group.groupby("tactical_role")["line_depth_m"].first().to_dict()
        defence = depths.get("Defensa")
        midfield = depths.get("Centrocampista")
        attack = depths.get("Delantero")
        defenders = group[group["tactical_role"].eq("Defensa")]
        rows.append({
            "team": team,
            "defence_midfield_m": abs(float(midfield) - float(defence)) if defence is not None and midfield is not None else np.nan,
            "midfield_attack_m": abs(float(attack) - float(midfield)) if midfield is not None and attack is not None else np.nan,
            "defence_attack_m": abs(float(attack) - float(defence)) if defence is not None and attack is not None else np.nan,
            "defensive_width_m": float(defenders["y_m"].max() - defenders["y_m"].min()) if len(defenders) >= 2 else np.nan,
            "team_length_m": float(group["x_m"].max() - group["x_m"].min()) if len(group) >= 2 else np.nan,
        })
    return pd.DataFrame(rows, columns=columns)


def smooth_roles(tracks: pd.DataFrame, window: int = 9) -> pd.DataFrame:
    """Majority-filter role labels per tactical player number."""

    if tracks.empty or "tactical_role" not in tracks:
        return tracks.copy()
    result = tracks.sort_values(["team", "slot_number", "frame"]).copy()
    for (_, _), indexes in result[result["role"].eq("Jugador")].groupby(["team", "slot_number"]).groups.items():
        positions = list(indexes)
        values = result.loc[positions, "tactical_role"].astype(str)
        # Pandas rolling cannot return strings; calculate the local mode while
        # preserving deterministic tie-breaking from the current role.
        output: list[str] = []
        radius = max(0, int(window) // 2)
        raw_values = values.tolist()
        for offset, current in enumerate(raw_values):
            local = raw_values[max(0, offset - radius): offset + radius + 1]
            counts = {role: local.count(role) for role in set(local)}
            output.append(max(counts, key=lambda role: (counts[role], role == current)))
        result.loc[positions, "tactical_role"] = output
    return result.sort_index()
