"""Configuration shared by processing, tactics, UI and exports."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CENTRAL_WEIGHTS_DIR = (
    PROJECT_ROOT
    / "club_data"
    / "entrenamiento"
    / "combinado"
    / "runs"
    / "futbol_club_deteccion_v1_yolo11n"
    / "weights"
)
DEFAULT_MODEL_PATH = str(CENTRAL_WEIGHTS_DIR / "BASE_yolo11n.pt")


# A player detection should normally have its feet over the playing surface.
# This rejects most spectators, substitutes and advertising-board detections
# when a generic COCO ``person`` model is used. It is deliberately kept as a
# configuration constant so a football-specific model can use a lower value.
MIN_PLAYER_GRASS_SCORE = 0.14


@dataclass(frozen=True)
class PitchConfig:
    length_m: float = 105.0
    width_m: float = 68.0


@dataclass(frozen=True)
class TrackingConfig:
    confidence: float = 0.25
    sample_stride: int = 2
    max_players_per_team: int = 11
    max_interpolation_frames: int = 6
    tracker_lost_buffer: int = 60
    tracker_match_threshold: float = 0.65
    min_player_grass_score: float = MIN_PLAYER_GRASS_SCORE


@dataclass(frozen=True)
class TacticalConfig:
    formation_blue: str = "4-3-3"
    formation_red: str = "4-3-3"
    attack_blue: str = "+x"
    attack_red: str = "-x"


@dataclass(frozen=True)
class AnalysisConfig:
    model_path: str = DEFAULT_MODEL_PATH
    device: str = "auto"
    max_seconds: float | None = None
    calibration_points: tuple[tuple[float, float], ...] | None = None
    pitch: PitchConfig = field(default_factory=PitchConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    tactics: TacticalConfig = field(default_factory=TacticalConfig)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
