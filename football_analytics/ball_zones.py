"""Optional detected/manual ball-zone intervals that never invent a ball point."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from .geometry import PITCH_LENGTH_M

VALID_BALL_ZONES = ("Izquierda", "Centro", "Derecha")


@dataclass(frozen=True)
class BallZoneInterval:
    start_s: float
    end_s: float
    zone: str

    def validate(self) -> None:
        if self.start_s < 0 or self.end_s <= self.start_s:
            raise ValueError("El intervalo del balón debe tener inicio >= 0 y final > inicio.")
        if self.zone not in VALID_BALL_ZONES:
            raise ValueError(f"Zona de balón no válida: {self.zone}")


def save_ball_intervals(path: str | Path, intervals: list[BallZoneInterval]) -> Path:
    for interval in intervals:
        interval.validate()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps([asdict(interval) for interval in intervals], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return target


def load_ball_intervals(path: str | Path) -> list[BallZoneInterval]:
    source = Path(path)
    if not source.is_file():
        return []
    intervals = [BallZoneInterval(**item) for item in json.loads(source.read_text(encoding="utf-8"))]
    for interval in intervals:
        interval.validate()
    return intervals


def _detected_zone(x_m: float) -> str:
    if x_m < PITCH_LENGTH_M / 3:
        return "Izquierda"
    if x_m < PITCH_LENGTH_M * 2 / 3:
        return "Centro"
    return "Derecha"


def build_ball_zone_timeline(
    tracks: pd.DataFrame,
    manual_intervals: list[BallZoneInterval] | None = None,
    minimum_confidence: float = 0.25,
) -> pd.DataFrame:
    """Build per-frame zone labels; manual intervals contain no fake position."""

    columns = ["frame", "time_s", "zone_ball", "source", "confidence", "x_m", "y_m"]
    if tracks.empty:
        return pd.DataFrame(columns=columns)
    frame_times = tracks.groupby("frame", as_index=False)["time_s"].first()
    balls = tracks[
        tracks["role"].eq("Balón") & tracks["confidence"].ge(float(minimum_confidence))
    ].sort_values("confidence", ascending=False).drop_duplicates("frame")
    ball_lookup = balls.set_index("frame").to_dict(orient="index")
    intervals = manual_intervals or []
    rows: list[dict[str, object]] = []
    for record in frame_times.itertuples(index=False):
        frame = int(record.frame)
        time_s = float(record.time_s)
        detected = ball_lookup.get(frame)
        if detected is not None:
            rows.append({
                "frame": frame,
                "time_s": time_s,
                "zone_ball": _detected_zone(float(detected["x_m"])),
                "source": "detected",
                "confidence": float(detected["confidence"]),
                "x_m": float(detected["x_m"]),
                "y_m": float(detected["y_m"]),
            })
            continue
        manual = next((item for item in intervals if item.start_s <= time_s <= item.end_s), None)
        if manual:
            rows.append({
                "frame": frame,
                "time_s": time_s,
                "zone_ball": manual.zone,
                "source": "manual",
                "confidence": None,
                "x_m": None,
                "y_m": None,
            })
    return pd.DataFrame(rows, columns=columns)


def filter_tracks_by_ball_zone(
    tracks: pd.DataFrame,
    timeline: pd.DataFrame,
    zone: str,
) -> pd.DataFrame:
    if zone not in VALID_BALL_ZONES:
        raise ValueError(f"Zona de balón no válida: {zone}")
    frames = timeline.loc[timeline["zone_ball"].eq(zone), "frame"].astype(int)
    return tracks[tracks["frame"].isin(frames)].copy()

