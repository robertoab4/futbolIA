"""Persistent manual team, number, role and identity corrections."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd


VALID_TEAMS = {"Azul", "Rojo"}
VALID_ROLES = {"Portero", "Defensa", "Centrocampista", "Delantero", "Desconocido"}


@dataclass
class PlayerCorrection:
    track_id: int
    team: str | None = None
    number: int | None = None
    tactical_role: str | None = None
    goalkeeper: bool = False
    merge_into: int | None = None
    locked: bool = False

    def validate(self) -> None:
        if self.team is not None and self.team not in VALID_TEAMS:
            raise ValueError(f"Equipo no válido para track {self.track_id}: {self.team}")
        if self.number is not None and not 1 <= int(self.number) <= 11:
            raise ValueError(f"El número del track {self.track_id} debe estar entre 1 y 11.")
        if self.goalkeeper and self.number not in (None, 1):
            raise ValueError("Un jugador marcado como portero debe utilizar el número 1.")
        if self.tactical_role is not None and self.tactical_role not in VALID_ROLES:
            raise ValueError(f"Rol no válido para track {self.track_id}: {self.tactical_role}")


@dataclass
class CorrectionSet:
    video_key: str = ""
    players: list[PlayerCorrection] = field(default_factory=list)
    attack_blue: str = "+x"
    attack_red: str = "-x"
    halftime_s: float | None = None

    def validate(self) -> None:
        seen: set[tuple[str, int]] = set()
        for correction in self.players:
            correction.validate()
            if correction.team and correction.number:
                key = (correction.team, int(correction.number))
                if key in seen:
                    raise ValueError(f"El número {key[1]} está duplicado en el equipo {key[0]}.")
                seen.add(key)

    def by_track(self) -> dict[int, PlayerCorrection]:
        return {int(item.track_id): item for item in self.players}


def save_corrections(path: str | Path, corrections: CorrectionSet) -> Path:
    corrections.validate()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(asdict(corrections), ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def load_corrections(path: str | Path) -> CorrectionSet:
    source = Path(path)
    if not source.is_file():
        return CorrectionSet()
    payload = json.loads(source.read_text(encoding="utf-8"))
    result = CorrectionSet(
        video_key=str(payload.get("video_key", "")),
        players=[PlayerCorrection(**item) for item in payload.get("players", [])],
        attack_blue=str(payload.get("attack_blue", "+x")),
        attack_red=str(payload.get("attack_red", "-x")),
        halftime_s=payload.get("halftime_s"),
    )
    result.validate()
    return result


def build_role_correction_export(tracks: pd.DataFrame, corrections: CorrectionSet) -> pd.DataFrame:
    """Export labelled track observations for a future tactical-role model.

    These labels are deliberately separate from YOLO object classes. They are
    useful for validating or training a later role classifier that consumes
    tracked field coordinates and temporal context.
    """

    columns = [
        "frame", "time_s", "track_id", "team", "slot_number", "x_m", "y_m",
        "x_m_raw", "y_m_raw", "confidence", "status", "corrected_team",
        "corrected_number", "corrected_role", "goalkeeper", "locked",
    ]
    if tracks.empty or not corrections.players:
        return pd.DataFrame(columns=columns)
    players = tracks[tracks.get("role", pd.Series(index=tracks.index, dtype=object)).eq("Jugador")].copy()
    if players.empty:
        return pd.DataFrame(columns=columns)
    lookup = corrections.by_track()
    players = players[players["track_id"].astype(int).isin(lookup)].copy()
    if players.empty:
        return pd.DataFrame(columns=columns)
    players["corrected_team"] = players["track_id"].map(lambda value: lookup[int(value)].team)
    players["corrected_number"] = players["track_id"].map(lambda value: lookup[int(value)].number)
    players["corrected_role"] = players["track_id"].map(lambda value: lookup[int(value)].tactical_role)
    players["goalkeeper"] = players["track_id"].map(lambda value: lookup[int(value)].goalkeeper)
    players["locked"] = players["track_id"].map(lambda value: lookup[int(value)].locked)
    for column in columns:
        if column not in players:
            players[column] = None
    return players[columns].sort_values(["track_id", "frame"]).reset_index(drop=True)
