"""Persistent coach decisions for one analysed match.

Object detection answers *where a person is*.  The structures in this module
store the coach's decisions about *who that person is* and *what tactical job
they have*.  Manual decisions are deliberately kept outside the detector and
always take precedence over inferred metadata.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd


VALID_TEAMS = {"Azul", "Rojo"}
TACTICAL_POSITIONS = (
    "Portero",
    "Lateral derecho",
    "Central derecho",
    "Central",
    "Central izquierdo",
    "Lateral izquierdo",
    "Carrilero derecho",
    "Carrilero izquierdo",
    "Mediocentro",
    "Interior",
    "Extremo",
    "Delantero",
    "Otra posición personalizada",
)
POSITION_GROUPS = {
    "Portero": "Portero",
    "Lateral derecho": "Defensa",
    "Central derecho": "Defensa",
    "Central": "Defensa",
    "Central izquierdo": "Defensa",
    "Lateral izquierdo": "Defensa",
    "Carrilero derecho": "Defensa",
    "Carrilero izquierdo": "Defensa",
    "Mediocentro": "Centrocampista",
    "Interior": "Centrocampista",
    "Extremo": "Delantero",
    "Delantero": "Delantero",
    "Otra posición personalizada": "Desconocido",
}
VALID_ROLES = {"Portero", "Defensa", "Centrocampista", "Delantero", "Desconocido"}
DEFENSIVE_ORDER_TEMPLATES: dict[int, tuple[str, ...]] = {
    3: ("Central derecho", "Central", "Central izquierdo"),
    4: ("Lateral derecho", "Central derecho", "Central izquierdo", "Lateral izquierdo"),
    5: (
        "Carrilero derecho",
        "Central derecho",
        "Central",
        "Central izquierdo",
        "Carrilero izquierdo",
    ),
}


def position_group(position: str | None, fallback: str = "Desconocido") -> str:
    """Translate a detailed manual position into its broad display group."""

    if not position:
        return fallback if fallback in VALID_ROLES else "Desconocido"
    return POSITION_GROUPS.get(str(position), fallback if fallback in VALID_ROLES else "Desconocido")


@dataclass
class PlayerCorrection:
    track_id: int
    team: str | None = None
    number: int | None = None
    tactical_role: str | None = None
    goalkeeper: bool = False
    merge_into: int | None = None
    locked: bool = False
    tactical_position: str | None = None
    custom_position: str | None = None
    player_name: str | None = None
    shirt_number: str | None = None

    def validate(self) -> None:
        if int(self.track_id) < 0:
            raise ValueError("El identificador de tracking no puede ser negativo.")
        if self.team is not None and self.team not in VALID_TEAMS:
            raise ValueError(f"Equipo no válido para track {self.track_id}: {self.team}")
        if self.number is not None and not 1 <= int(self.number) <= 11:
            raise ValueError(f"El número del track {self.track_id} debe estar entre 1 y 11.")
        if (self.goalkeeper or self.tactical_position == "Portero" or self.tactical_role == "Portero") and self.number not in (None, 1):
            raise ValueError("Un jugador marcado como portero debe utilizar el número táctico 1.")
        if self.tactical_role is not None and self.tactical_role not in VALID_ROLES:
            raise ValueError(f"Rol no válido para track {self.track_id}: {self.tactical_role}")
        if self.tactical_position is not None and self.tactical_position not in TACTICAL_POSITIONS:
            raise ValueError(f"Posición táctica no válida para track {self.track_id}: {self.tactical_position}")
        if self.tactical_position == "Otra posición personalizada" and not str(self.custom_position or "").strip():
            raise ValueError("Escribe el nombre de la posición personalizada.")
        if self.merge_into is not None and int(self.merge_into) == int(self.track_id):
            raise ValueError("Un track no se puede fusionar consigo mismo.")

    @property
    def display_position(self) -> str:
        if self.tactical_position == "Otra posición personalizada":
            return str(self.custom_position or "Otra posición")
        return str(self.tactical_position or self.tactical_role or "Sin asignar")


@dataclass
class IdentityCorrection:
    """Map a raw tracker fragment to a stable identity for a frame interval."""

    source_track_id: int
    target_track_id: int
    start_frame: int = 0
    end_frame: int | None = None

    def validate(self) -> None:
        if int(self.source_track_id) == int(self.target_track_id):
            raise ValueError("La identidad de origen y destino deben ser diferentes.")
        if int(self.start_frame) < 0:
            raise ValueError("El frame inicial no puede ser negativo.")
        if self.end_frame is not None and int(self.end_frame) < int(self.start_frame):
            raise ValueError("El frame final debe ser posterior al inicial.")


@dataclass
class TeamColourCalibration:
    """Coach-selected examples used to learn both real kits in one match."""

    blue_anchor_ids: list[int] = field(default_factory=list)
    red_anchor_ids: list[int] = field(default_factory=list)
    minimum_confidence: float = 0.18

    @property
    def active(self) -> bool:
        return bool(self.blue_anchor_ids and self.red_anchor_ids)

    def validate(self) -> None:
        blue = [int(value) for value in self.blue_anchor_ids]
        red = [int(value) for value in self.red_anchor_ids]
        if any(value < 0 for value in (*blue, *red)):
            raise ValueError("Los identificadores de muestra de equipación no pueden ser negativos.")
        if len(set(blue)) != len(blue) or len(set(red)) != len(red):
            raise ValueError("Una misma muestra de equipación no debe repetirse dentro de un equipo.")
        if set(blue) & set(red):
            raise ValueError("Un jugador no puede ser muestra de los dos equipos.")
        if bool(blue) != bool(red):
            raise ValueError("Selecciona al menos una muestra de cada equipo.")
        if not 0.0 <= float(self.minimum_confidence) <= 1.0:
            raise ValueError("La confianza mínima de equipos debe estar entre 0 y 1.")


@dataclass
class DefensiveLineSelection:
    """Ordered, manual selection of three to five defenders for one team."""

    team: str
    track_ids: list[int] = field(default_factory=list)
    order_labels: list[str] = field(default_factory=list)
    visible: bool = True
    max_estimation_frames: int = 6
    large_gap_m: float = 15.0

    def validate(self) -> None:
        if self.team not in VALID_TEAMS:
            raise ValueError(f"Equipo no válido para la línea defensiva: {self.team}")
        count = len(self.track_ids)
        if count not in DEFENSIVE_ORDER_TEMPLATES:
            raise ValueError("La línea defensiva debe tener tres, cuatro o cinco jugadores.")
        if len({int(value) for value in self.track_ids}) != count:
            raise ValueError("Un jugador no puede ocupar dos posiciones en la línea defensiva.")
        if not self.order_labels:
            self.order_labels = list(DEFENSIVE_ORDER_TEMPLATES[count])
        if len(self.order_labels) != count:
            raise ValueError("Cada defensor debe tener una posición dentro del orden.")
        if int(self.max_estimation_frames) < 0:
            raise ValueError("La duración de estimación no puede ser negativa.")
        if float(self.large_gap_m) <= 0:
            raise ValueError("El umbral de separación debe ser positivo.")


@dataclass
class HeatmapSettings:
    resolution_x: int = 84
    resolution_y: int = 54
    smoothing_sigma: float = 1.8
    opacity: float = 0.68
    minimum_confidence: float = 0.30
    normalization: str = "visible_time"
    orient_to_attack: bool = False

    def validate(self) -> None:
        if not 16 <= int(self.resolution_x) <= 300 or not 10 <= int(self.resolution_y) <= 200:
            raise ValueError("La resolución del mapa de calor está fuera del intervalo permitido.")
        if not 0.0 <= float(self.smoothing_sigma) <= 10.0:
            raise ValueError("El suavizado debe estar entre 0 y 10.")
        if not 0.05 <= float(self.opacity) <= 1.0:
            raise ValueError("La opacidad debe estar entre 0,05 y 1.")
        if not 0.0 <= float(self.minimum_confidence) <= 1.0:
            raise ValueError("La confianza del mapa de calor debe estar entre 0 y 1.")
        if self.normalization not in {"none", "samples", "visible_time"}:
            raise ValueError("Normalización de mapa de calor desconocida.")


@dataclass
class CorrectionSet:
    video_key: str = ""
    players: list[PlayerCorrection] = field(default_factory=list)
    identity_corrections: list[IdentityCorrection] = field(default_factory=list)
    defensive_lines: list[DefensiveLineSelection] = field(default_factory=list)
    attack_blue: str = "+x"
    attack_red: str = "-x"
    halftime_s: float | None = None
    switch_ends_at_halftime: bool = False
    pitch_length_m: float = 105.0
    pitch_width_m: float = 68.0
    team_colours: TeamColourCalibration = field(default_factory=TeamColourCalibration)
    heatmap: HeatmapSettings = field(default_factory=HeatmapSettings)

    def validate(self) -> None:
        seen: set[tuple[str, int]] = set()
        for correction in self.players:
            correction.validate()
            if correction.team and correction.number:
                key = (correction.team, int(correction.number))
                if key in seen:
                    raise ValueError(f"El número {key[1]} está duplicado en el equipo {key[0]}.")
                seen.add(key)
        for correction in self.identity_corrections:
            correction.validate()
        line_teams: set[str] = set()
        for selection in self.defensive_lines:
            selection.validate()
            if selection.team in line_teams:
                raise ValueError(f"Solo puede existir una línea defensiva para {selection.team}.")
            line_teams.add(selection.team)
        if self.attack_blue not in {"+x", "-x"} or self.attack_red not in {"+x", "-x"}:
            raise ValueError("La dirección de ataque debe ser +x o -x.")
        if float(self.pitch_length_m) <= 0 or float(self.pitch_width_m) <= 0:
            raise ValueError("Las dimensiones del terreno deben ser positivas.")
        self.team_colours.validate()
        self.heatmap.validate()

    def by_track(self) -> dict[int, PlayerCorrection]:
        return {int(item.track_id): item for item in self.players}

    def defensive_line(self, team: str) -> DefensiveLineSelection | None:
        return next((item for item in self.defensive_lines if item.team == team), None)


def apply_identity_corrections(tracks: pd.DataFrame, corrections: CorrectionSet) -> pd.DataFrame:
    """Apply interval-aware identity links without changing raw ``track_id``."""

    if tracks.empty:
        return tracks.copy()
    output = tracks.copy()
    if "internal_id" not in output:
        output["internal_id"] = output["track_id"].astype(int)
    output["internal_id"] = pd.to_numeric(output["internal_id"], errors="coerce").fillna(output["track_id"]).astype(int)
    for link in corrections.identity_corrections:
        mask = output["track_id"].astype(int).eq(int(link.source_track_id))
        if "frame" in output:
            mask &= output["frame"].astype(int).ge(int(link.start_frame))
            if link.end_frame is not None:
                mask &= output["frame"].astype(int).le(int(link.end_frame))
        output.loc[mask, "internal_id"] = int(link.target_track_id)
    for item in corrections.players:
        if item.merge_into is not None:
            output.loc[
                output["track_id"].astype(int).eq(int(item.track_id)),
                "internal_id",
            ] = int(item.merge_into)
    return output


def apply_manual_assignments(tracks: pd.DataFrame, corrections: CorrectionSet) -> pd.DataFrame:
    """Overlay coach assignments on cached detections without rerunning YOLO."""

    if tracks.empty:
        return tracks.copy()
    corrections.validate()
    output = tracks.copy()
    base_columns = {
        "internal_id": "source_internal_id",
        "team": "detected_team",
        "slot_number": "automatic_slot_number",
        "display_label": "automatic_display_label",
        "tactical_role": "detected_tactical_role",
        "tactical_position": "detected_tactical_position",
    }
    for current, base in base_columns.items():
        if current in output and base not in output:
            output[base] = output[current]
        if base in output:
            output[current] = output[base]
    output = apply_identity_corrections(output, corrections)
    defaults: dict[str, object] = {
        "tactical_position": "Sin asignar",
        "player_name": None,
        "shirt_number": None,
        "manual_assignment": False,
        "assignment_locked": False,
    }
    for column, value in defaults.items():
        if column not in output:
            output[column] = value
    output["player_name"] = None
    output["shirt_number"] = None
    output["manual_assignment"] = False
    output["assignment_locked"] = False
    role_series = output.get("role", pd.Series("Jugador", index=output.index, dtype=object))
    for item in corrections.players:
        canonical_id = int(item.merge_into if item.merge_into is not None else item.track_id)
        mask = output["internal_id"].astype(int).eq(canonical_id)
        mask |= output["track_id"].astype(int).eq(int(item.track_id))
        if item.team:
            output.loc[mask & role_series.eq("Jugador"), "team"] = item.team
        if item.number is not None:
            output.loc[mask, "slot_number"] = int(item.number)
            output.loc[mask, "display_label"] = str(int(item.number))
        detailed = item.display_position
        if item.tactical_position or item.tactical_role:
            output.loc[mask, "tactical_position"] = detailed
            broad = position_group(item.tactical_position, item.tactical_role or "Desconocido")
            output.loc[mask, "tactical_role"] = broad
        is_goalkeeper = item.goalkeeper or item.tactical_position == "Portero" or item.tactical_role == "Portero"
        if is_goalkeeper:
            output.loc[mask, "tactical_role"] = "Portero"
            output.loc[mask, "tactical_position"] = "Portero"
            output.loc[mask, "slot_number"] = 1
            output.loc[mask, "display_label"] = "1"
        output.loc[mask, "player_name"] = str(item.player_name).strip() if item.player_name else None
        output.loc[mask, "shirt_number"] = str(item.shirt_number).strip() if item.shirt_number else None
        output.loc[mask, "manual_assignment"] = True
        output.loc[mask, "assignment_locked"] = bool(item.locked)
    if {"frame", "team", "role"}.issubset(output.columns):
        keep = pd.Series(True, index=output.index)
        player_rows = output[
            output["role"].eq("Jugador")
            & output["team"].isin(VALID_TEAMS)
        ]
        for (_frame, _team), indexes in player_rows.groupby(["frame", "team"]).groups.items():
            group = output.loc[list(indexes)].copy()
            confidence = pd.to_numeric(
                group.get("confidence", pd.Series(0.0, index=group.index)),
                errors="coerce",
            ).fillna(0.0)
            group["_confidence"] = confidence
            group = group.sort_values(
                ["assignment_locked", "manual_assignment", "_confidence"],
                ascending=False,
            )
            if len(group) > 11:
                keep.loc[group.index[11:]] = False
                group = group.iloc[:11]
            used_numbers: set[int] = set()
            available = list(range(1, 12))
            for index, row in group.iterrows():
                requested = row.get("slot_number")
                number = int(requested) if pd.notna(requested) and 1 <= int(requested) <= 11 else None
                if number in used_numbers:
                    number = None
                if number is None:
                    number = next((value for value in available if value not in used_numbers), None)
                if number is not None:
                    used_numbers.add(number)
                    output.at[index, "slot_number"] = number
                    output.at[index, "display_label"] = str(number)
        output = output[keep].copy()
    output["slot_number"] = pd.to_numeric(output.get("slot_number"), errors="coerce").astype("Int64")
    return output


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
        identity_corrections=[IdentityCorrection(**item) for item in payload.get("identity_corrections", [])],
        defensive_lines=[DefensiveLineSelection(**item) for item in payload.get("defensive_lines", [])],
        attack_blue=str(payload.get("attack_blue", "+x")),
        attack_red=str(payload.get("attack_red", "-x")),
        halftime_s=payload.get("halftime_s"),
        switch_ends_at_halftime=bool(payload.get("switch_ends_at_halftime", False)),
        pitch_length_m=float(payload.get("pitch_length_m", 105.0)),
        pitch_width_m=float(payload.get("pitch_width_m", 68.0)),
        team_colours=TeamColourCalibration(**payload.get("team_colours", {})),
        heatmap=HeatmapSettings(**payload.get("heatmap", {})),
    )
    result.validate()
    return result


def build_role_correction_export(tracks: pd.DataFrame, corrections: CorrectionSet) -> pd.DataFrame:
    """Export manually reviewed tactical observations for future research."""

    columns = [
        "frame", "time_s", "track_id", "internal_id", "team", "slot_number",
        "x_m", "y_m", "x_m_raw", "y_m_raw", "confidence", "status",
        "corrected_team", "corrected_number", "corrected_role",
        "corrected_position", "player_name", "shirt_number", "goalkeeper", "locked",
    ]
    if tracks.empty or not corrections.players:
        return pd.DataFrame(columns=columns)
    players = apply_manual_assignments(tracks, corrections)
    players = players[players.get("role", pd.Series(index=players.index, dtype=object)).eq("Jugador")].copy()
    manual_ids = set(corrections.by_track())
    players = players[
        players["track_id"].astype(int).isin(manual_ids)
        | players["internal_id"].astype(int).isin(manual_ids)
    ].copy()
    if players.empty:
        return pd.DataFrame(columns=columns)
    lookup = corrections.by_track()

    def correction_for(row: pd.Series) -> PlayerCorrection | None:
        return lookup.get(int(row["track_id"])) or lookup.get(int(row["internal_id"]))

    selected = players.apply(correction_for, axis=1)
    players["corrected_team"] = [item.team if item else None for item in selected]
    players["corrected_number"] = [item.number if item else None for item in selected]
    players["corrected_role"] = [item.tactical_role if item else None for item in selected]
    players["corrected_position"] = [item.display_position if item else None for item in selected]
    players["goalkeeper"] = [item.goalkeeper if item else False for item in selected]
    players["locked"] = [item.locked if item else False for item in selected]
    for column in columns:
        if column not in players:
            players[column] = None
    return players[columns].sort_values(["internal_id", "frame"]).reset_index(drop=True)
