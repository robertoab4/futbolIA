"""Turn raw tracker IDs into a constrained, coach-facing 1–11 roster."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from .corrections import CorrectionSet
from .config import MIN_PLAYER_GRASS_SCORE


FORMATION_ROLES: dict[str, list[str]] = {
    "4-3-3": ["Portero"] + ["Defensa"] * 4 + ["Centrocampista"] * 3 + ["Delantero"] * 3,
    "4-4-2": ["Portero"] + ["Defensa"] * 4 + ["Centrocampista"] * 4 + ["Delantero"] * 2,
    "4-2-3-1": ["Portero"] + ["Defensa"] * 4 + ["Centrocampista"] * 5 + ["Delantero"],
    "Manual (correcciones)": ["Portero"] + ["Desconocido"] * 10,
}


def formation_roles(formation: str) -> list[str]:
    return FORMATION_ROLES.get(formation, FORMATION_ROLES["4-3-3"]).copy()


def _automatic_role_map(rows: pd.DataFrame) -> dict[int, str]:
    """Infer three stable depth bands from each tactical slot's median position."""

    field_players = rows[rows["slot_number"].notna() & rows["slot_number"].ne(1)].copy()
    if field_players.empty:
        return {}
    directions = field_players.get(
        "attack_direction",
        pd.Series("+x", index=field_players.index, dtype=object),
    )
    field_players["_oriented_depth"] = np.where(
        directions.eq("+x"),
        field_players["x_m"].astype(float),
        105.0 - field_players["x_m"].astype(float),
    )
    medians = (
        field_players.groupby("slot_number")["_oriented_depth"]
        .median()
        .sort_values()
    )
    role_map: dict[int, str] = {1: "Portero"}
    for role, slots in zip(
        ("Defensa", "Centrocampista", "Delantero"),
        np.array_split(medians.index.astype(int).to_numpy(), 3),
    ):
        role_map.update({int(slot): role for slot in slots})
    return role_map


def formation_slot_positions(formation: str, attack_direction: str) -> dict[int, tuple[float, float]]:
    roles = formation_roles(formation)
    positions: dict[int, tuple[float, float]] = {1: (3.0 if attack_direction == "+x" else 102.0, 34.0)}
    depths = {"Defensa": 22.0, "Centrocampista": 52.0, "Delantero": 82.0}
    for role in ("Defensa", "Centrocampista", "Delantero"):
        slots = [index + 1 for index, value in enumerate(roles) if value == role]
        for lateral_index, slot in enumerate(slots, start=1):
            x = depths[role] if attack_direction == "+x" else 105.0 - depths[role]
            y = 68.0 * lateral_index / (len(slots) + 1)
            positions[slot] = (x, y)
    return positions


def _track_scores(players: pd.DataFrame) -> dict[int, float]:
    if players.empty:
        return {}
    stats = players.groupby("track_id").agg(
        observations=("frame", "nunique"),
        confidence=("confidence", "mean"),
        grass_score=("grass_score", "mean") if "grass_score" in players else ("confidence", lambda _: 1.0),
    )
    maximum = max(float(stats["observations"].max()), 1.0)
    return {
        int(track_id): (
            float(row["confidence"]) * 0.40
            + float(row["observations"]) / maximum * 0.35
            + float(row["grass_score"]) * 0.25
        )
        for track_id, row in stats.iterrows()
    }


def _attack_sign(team: str, attack_blue: str, attack_red: str) -> int:
    direction = attack_blue if team == "Azul" else attack_red
    return 1 if direction == "+x" else -1


def _choose_goalkeeper(rows: pd.DataFrame, team: str, attack_blue: str, attack_red: str) -> int:
    if "goalkeeper_candidate" in rows:
        detected = rows[rows["goalkeeper_candidate"].fillna(False).astype(bool)]
        if not detected.empty:
            rows = detected
    sign = _attack_sign(team, attack_blue, attack_red)
    ordered = rows.sort_values(["x_m", "confidence"], ascending=[sign > 0, False])
    return int(ordered.iloc[0]["track_id"])


def _greedy_match(
    rows: pd.DataFrame,
    available_slots: list[int],
    slot_positions: dict[int, tuple[float, float]],
    id_column: str = "internal_id",
) -> dict[int, int]:
    assignments: dict[int, int] = {}
    pairs: list[tuple[float, int, int]] = []
    for _, row in rows.iterrows():
        track_id = int(row[id_column])
        for slot in available_slots:
            previous = slot_positions.get(slot)
            distance = 1e6 if previous is None else (
                (float(row["x_m"]) - previous[0]) ** 2 + (float(row["y_m"]) - previous[1]) ** 2
            )
            pairs.append((distance, track_id, slot))
    used_tracks: set[int] = set()
    used_slots: set[int] = set()
    for _, track_id, slot in sorted(pairs):
        if track_id in used_tracks or slot in used_slots:
            continue
        assignments[track_id] = slot
        used_tracks.add(track_id)
        used_slots.add(slot)
    remaining_tracks = [
        int(value) for value in rows.sort_values(["x_m", "y_m"])[id_column]
        if int(value) not in used_tracks
    ]
    remaining_slots = [slot for slot in available_slots if slot not in used_slots]
    assignments.update(dict(zip(remaining_tracks, remaining_slots)))
    return assignments


def assign_tactical_roster(
    tracks: pd.DataFrame,
    corrections: CorrectionSet | None = None,
    formation_blue: str = "4-3-3",
    formation_red: str = "4-3-3",
    attack_blue: str = "+x",
    attack_red: str = "-x",
    max_players_per_team: int = 11,
    sample_stride: int = 1,
    max_interpolation_samples: int = 3,
    min_grass_score: float = MIN_PLAYER_GRASS_SCORE,
    calibrated: bool = True,
    halftime_s: float | None = None,
    switch_ends_at_halftime: bool = False,
) -> pd.DataFrame:
    """Assign visible detections to unique tactical slots without inventing rows.

    A frame contains at most eleven players per team. Missing or out-of-frame
    players are absent. Tracker fragments may inherit a vacant slot from the
    nearest last known *visible* location, but no interpolated position is
    generated here.
    """

    if tracks.empty:
        return tracks.copy()
    source = tracks.copy()
    if "role" not in source:
        source["role"] = "Jugador"
    if "confidence" not in source:
        source["confidence"] = 0.0
    source["internal_id"] = source["track_id"].astype(int)
    correction_set = corrections or CorrectionSet()
    correction_set.validate()
    manual = correction_set.by_track()

    for track_id, correction in manual.items():
        mask = source["track_id"].astype(int).eq(track_id)
        if correction.merge_into is not None:
            source.loc[mask, "internal_id"] = int(correction.merge_into)
        if correction.team:
            source.loc[mask & source["role"].eq("Jugador"), "team"] = correction.team

    players = source[source["role"].eq("Jugador") & source["team"].isin(["Azul", "Rojo"])].copy()
    if "grass_score" in players:
        players = players[players["grass_score"].ge(float(min_grass_score))].copy()
    if calibrated:
        players = players[
            players["x_m"].between(-1.5, 106.5)
            & players["y_m"].between(-1.5, 69.5)
        ].copy()
    officials = source[~source["role"].eq("Jugador")].copy()
    scores = _track_scores(players)
    output: list[pd.DataFrame] = []
    track_slots: dict[tuple[str, int], int] = {}
    slot_positions: dict[str, dict[int, tuple[float, float]]] = defaultdict(dict)
    slot_positions["Azul"].update(formation_slot_positions(formation_blue, attack_blue))
    slot_positions["Rojo"].update(formation_slot_positions(formation_red, attack_red))

    for frame, frame_rows in players.groupby("frame", sort=True):
        current_time = float(frame_rows["time_s"].iloc[0]) if "time_s" in frame_rows else 0.0
        after_halftime = bool(
            switch_ends_at_halftime and halftime_s is not None and halftime_s > 0 and current_time >= halftime_s
        )
        current_attack_blue = ("-x" if attack_blue == "+x" else "+x") if after_halftime else attack_blue
        current_attack_red = ("-x" if attack_red == "+x" else "+x") if after_halftime else attack_red
        for team in ("Azul", "Rojo"):
            rows = frame_rows[frame_rows["team"].eq(team)].copy()
            if rows.empty:
                continue
            rows = rows.sort_values("confidence", ascending=False).drop_duplicates("internal_id")
            rows["_manual"] = rows["track_id"].map(
                lambda value: int(value) in manual and bool(manual[int(value)].locked)
            )
            rows["_persistent"] = rows["internal_id"].map(
                lambda value: (team, int(value)) in track_slots
            )
            rows["_score"] = rows["track_id"].map(lambda value: scores.get(int(value), 0.0))
            rows = rows.sort_values(
                ["_manual", "_persistent", "_score", "confidence"],
                ascending=False,
            ).head(max_players_per_team)

            assigned: dict[int, int] = {}
            used_slots: set[int] = set()
            for _, row in rows.iterrows():
                raw_id = int(row["track_id"])
                internal_id = int(row["internal_id"])
                correction = manual.get(raw_id)
                requested = 1 if correction and correction.goalkeeper else (
                    int(correction.number) if correction and correction.number else None
                )
                if requested and requested not in used_slots:
                    assigned[internal_id] = requested
                    used_slots.add(requested)
                    track_slots[(team, internal_id)] = requested

            # A model-detected goalkeeper near the defended goal has priority
            # over a stale automatic slot assignment from a fragmented track.
            if 1 not in used_slots and "goalkeeper_candidate" in rows:
                candidates = rows[
                    rows["goalkeeper_candidate"].fillna(False).astype(bool)
                    & ~rows["internal_id"].astype(int).isin(assigned)
                ]
                if not candidates.empty:
                    keeper_track = _choose_goalkeeper(
                        candidates,
                        team,
                        current_attack_blue,
                        current_attack_red,
                    )
                    keeper_internal = int(
                        candidates.loc[
                            candidates["track_id"].astype(int).eq(keeper_track),
                            "internal_id",
                        ].iloc[0]
                    )
                    assigned[keeper_internal] = 1
                    used_slots.add(1)
                    track_slots[(team, keeper_internal)] = 1

            for internal_id in rows["internal_id"].astype(int):
                existing = track_slots.get((team, internal_id))
                if internal_id not in assigned and existing and existing not in used_slots:
                    assigned[internal_id] = existing
                    used_slots.add(existing)

            if 1 not in used_slots:
                unassigned = rows[~rows["internal_id"].astype(int).isin(assigned)]
                if not unassigned.empty:
                    keeper_track = _choose_goalkeeper(unassigned, team, current_attack_blue, current_attack_red)
                    keeper_internal = int(
                        unassigned.loc[unassigned["track_id"].astype(int).eq(keeper_track), "internal_id"].iloc[0]
                    )
                    assigned[keeper_internal] = 1
                    used_slots.add(1)
                    track_slots[(team, keeper_internal)] = 1

            remaining = rows[~rows["internal_id"].astype(int).isin(assigned)].copy()
            available = [slot for slot in range(2, max_players_per_team + 1) if slot not in used_slots]
            matched = _greedy_match(
                remaining.drop_duplicates("internal_id"),
                available,
                slot_positions[team],
            )
            assigned.update(matched)

            rows["slot_number"] = rows["internal_id"].astype(int).map(assigned)
            rows = rows.dropna(subset=["slot_number"]).copy()
            rows["slot_number"] = rows["slot_number"].astype(int)
            role_map = formation_roles(formation_blue if team == "Azul" else formation_red)
            # The homography is required for metric distances, not for the
            # relative tactical bands.  When calibration is absent, x_m/y_m
            # are still normalized field coordinates and can classify roles
            # and connect lines without presenting distances as metres.
            rows["tactical_role"] = rows["slot_number"].map(
                lambda slot: role_map[int(slot) - 1]
            )
            for index, row in rows.iterrows():
                correction = manual.get(int(row["track_id"]))
                if correction and correction.tactical_role:
                    rows.loc[index, "tactical_role"] = correction.tactical_role
                slot = int(row["slot_number"])
                internal_id = int(row["internal_id"])
                track_slots[(team, internal_id)] = slot
                slot_positions[team][slot] = (float(row["x_m"]), float(row["y_m"]))
            rows["display_label"] = rows["slot_number"].astype(str)
            rows["attack_direction"] = current_attack_blue if team == "Azul" else current_attack_red
            rows["status"] = "visible"
            rows["inferred"] = False
            output.append(rows.drop(columns=["_manual", "_persistent", "_score"], errors="ignore"))

        frame_officials = officials[officials["frame"].eq(frame)].copy()
        if not frame_officials.empty:
            referees = frame_officials[frame_officials["role"].eq("Arbitro")].nlargest(1, "confidence")
            assistants = frame_officials[frame_officials["role"].eq("Linier")].nlargest(2, "confidence")
            balls = frame_officials[frame_officials["role"].eq("Balón")].nlargest(1, "confidence")
            selected = pd.concat([referees, assistants, balls], ignore_index=True)
            if not selected.empty:
                selected["status"] = "visible"
                selected["inferred"] = False
                output.append(selected)

    if not output:
        return source.iloc[0:0].copy()
    result = pd.concat(output, ignore_index=True, sort=False)
    result["slot_number"] = pd.to_numeric(result.get("slot_number"), errors="coerce").astype("Int64")
    result = result.sort_values(["team", "slot_number", "frame", "track_id"], na_position="last").reset_index(drop=True)
    result["x_m_raw"] = result["x_m"]
    result["y_m_raw"] = result["y_m"]
    player_mask = result["role"].eq("Jugador")
    for (_, _), indexes in result[player_mask].groupby(["team", "slot_number"]).groups.items():
        ordered = result.loc[list(indexes)].sort_values("frame")
        result.loc[ordered.index, "x_m"] = ordered["x_m"].rolling(3, min_periods=1).median().to_numpy()
        result.loc[ordered.index, "y_m"] = ordered["y_m"].rolling(3, min_periods=1).median().to_numpy()
    result = result.sort_values(["frame", "team", "slot_number", "track_id"], na_position="last").reset_index(drop=True)
    result = interpolate_short_gaps(
        result,
        sample_stride=max(1, int(sample_stride)),
        max_missing_samples=max(0, int(max_interpolation_samples)),
    )
    for team, formation in (("Azul", formation_blue), ("Rojo", formation_red)):
        if formation != "Automática":
            continue
        team_mask = result["role"].eq("Jugador") & result["team"].eq(team)
        inferred_roles = _automatic_role_map(result[team_mask])
        result.loc[team_mask, "tactical_role"] = result.loc[team_mask, "slot_number"].map(
            lambda slot: inferred_roles.get(int(slot), "Desconocido") if pd.notna(slot) else "Desconocido"
        )
    for track_id, correction in manual.items():
        if not correction.tactical_role:
            continue
        result.loc[
            result["track_id"].astype(int).eq(track_id),
            "tactical_role",
        ] = correction.tactical_role
    return result


def interpolate_short_gaps(
    tracks: pd.DataFrame,
    sample_stride: int = 1,
    max_missing_samples: int = 3,
) -> pd.DataFrame:
    """Interpolate only bounded short gaps; never extrapolate out of frame."""

    if tracks.empty or max_missing_samples <= 0:
        return tracks.copy()
    additions: list[dict[str, object]] = []
    players = tracks[tracks["role"].eq("Jugador") & tracks["slot_number"].notna()]
    numeric_columns = [
        "time_s", "x1_px", "y1_px", "x2_px", "y2_px", "x_px", "y_px",
        "x_m", "y_m", "x_m_raw", "y_m_raw",
    ]
    for (_, _), group in players.groupby(["team", "slot_number"], sort=False):
        ordered = group.sort_values("frame")
        for (_, previous), (_, following) in zip(ordered.iloc[:-1].iterrows(), ordered.iloc[1:].iterrows()):
            frame_gap = int(following["frame"]) - int(previous["frame"])
            if frame_gap <= sample_stride:
                continue
            missing = frame_gap // sample_stride - 1
            if missing <= 0 or missing > max_missing_samples or frame_gap % sample_stride:
                continue
            for offset in range(1, missing + 1):
                ratio = offset / (missing + 1)
                row = previous.to_dict()
                row["frame"] = int(previous["frame"]) + offset * sample_stride
                for column in numeric_columns:
                    if column in previous and pd.notna(previous.get(column)) and pd.notna(following.get(column)):
                        row[column] = float(previous[column]) + (float(following[column]) - float(previous[column])) * ratio
                row["confidence"] = round(min(float(previous["confidence"]), float(following["confidence"])) * 0.5, 4)
                row["status"] = "interpolated"
                row["inferred"] = True
                row["class_name"] = "interpolated"
                additions.append(row)
    if not additions:
        return tracks.copy()
    result = pd.concat([tracks, pd.DataFrame(additions)], ignore_index=True, sort=False)
    result["slot_number"] = pd.to_numeric(result["slot_number"], errors="coerce").astype("Int64")
    return result.sort_values(["frame", "team", "slot_number", "status"], na_position="last").reset_index(drop=True)


def validate_roster(tracks: pd.DataFrame) -> list[str]:
    errors: list[str] = []
    players = tracks[tracks.get("role", pd.Series(index=tracks.index, dtype=object)).eq("Jugador")]
    for (frame, team), group in players.groupby(["frame", "team"]):
        numbers = group["slot_number"].dropna().astype(int)
        if len(group) > 11:
            errors.append(f"Frame {frame}, {team}: hay {len(group)} jugadores.")
        if numbers.duplicated().any():
            errors.append(f"Frame {frame}, {team}: números duplicados.")
        if not numbers.between(1, 11).all():
            errors.append(f"Frame {frame}, {team}: número fuera de 1–11.")
        keepers = group[group.get("tactical_role", "").eq("Portero")]
        if not keepers.empty and not keepers["slot_number"].astype(int).eq(1).all():
            errors.append(f"Frame {frame}, {team}: el portero no usa el número 1.")
    return errors
