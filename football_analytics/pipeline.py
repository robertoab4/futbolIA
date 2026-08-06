"""Video detection, tracking and export pipeline."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .geometry import PitchTransform, build_pitch_transform, estimate_pitch_corners, zone_name
from .metrics import build_player_summary
from .assignments import assign_tactical_roster, validate_roster
from .config import DEFAULT_MODEL_PATH, MIN_PLAYER_GRASS_SCORE
from .corrections import CorrectionSet, apply_manual_assignments
from .defensive_line import METRIC_COLUMNS, build_defensive_line_metrics
from .trajectory import TrajectoryConfig, foot_contact_from_box, stabilize_trajectories

PLAYER_NAMES = {
    "person", "player", "football-player", "football player", "athlete",
    "goalkeeper", "goal keeper", "goolkeaper", "keeper", "soccer-player", "soccer player",
}
GOALKEEPER_NAMES = {"goalkeeper", "goal keeper", "goolkeaper", "keeper"}
OFFICIAL_NAMES = {
    "referee", "official", "match official", "assistant referee", "assistant_referee",
    "linesman", "lineman", "assistant-referee", "fourth official",
}
BALL_NAMES = {"ball", "football", "soccer ball", "sports ball"}
TRACKABLE_NAMES = PLAYER_NAMES | OFFICIAL_NAMES | BALL_NAMES
PIPELINE_CACHE_VERSION = 11
LOGGER = logging.getLogger("football_analytics.pipeline")


@dataclass
class AnalysisResult:
    tracks: pd.DataFrame
    player_summary: pd.DataFrame
    line_metrics: pd.DataFrame
    fps: float
    total_frames: int
    width: int
    height: int
    sample_stride: int
    calibrated: bool
    calibration_quality: float = 0.0
    homography: list[list[float]] | None = None
    pitch_length_m: float = 105.0
    pitch_width_m: float = 68.0
    device: str = "CPU"
    source_name: str = "video"
    warnings: list[str] = field(default_factory=list)

    @property
    def duration_s(self) -> float:
        return self.total_frames / self.fps if self.fps > 0 else 0.0


def _make_tracker():
    import supervision as sv

    # Supervision 0.28 still exposes ByteTrack while the project is moving the
    # tracker into the separate `trackers` package. This keeps the app pinned to
    # the documented, stable Supervision API for the MVP.
    return sv.ByteTrack(
        track_activation_threshold=0.25,
        # A slightly longer memory and a less strict match threshold reduce
        # unnecessary ID changes in wide football footage.
        lost_track_buffer=60,
        minimum_matching_threshold=0.65,
        minimum_consecutive_frames=1,
    )


def _model_trackable_class_ids(model) -> list[int] | None:
    names = getattr(model, "names", {}) or {}
    if isinstance(names, list):
        names = {index: value for index, value in enumerate(names)}
    trackable_names = {_normalise_class_name(name) for name in TRACKABLE_NAMES}
    matching = [int(index) for index, name in names.items() if _normalise_class_name(name) in trackable_names]
    return matching or None


def _normalise_class_name(name: object) -> str:
    return str(name).strip().lower().replace("_", " ").replace("-", " ")


def _role_from_class_name(name: object) -> str:
    normalised = _normalise_class_name(name)
    if normalised in BALL_NAMES:
        return "Balón"
    if normalised in OFFICIAL_NAMES:
        return "Arbitro" if "assistant" not in normalised and "line" not in normalised and "lineman" not in normalised else "Linier"
    return "Jugador"


def _is_goalkeeper_class(name: object) -> bool:
    return _normalise_class_name(name) in GOALKEEPER_NAMES


def resolve_device(requested: str = "auto") -> tuple[object, str]:
    """Return an Ultralytics device value and a human-readable label."""

    requested = (requested or "auto").strip().lower()
    try:
        import torch
        cuda_available = bool(torch.cuda.is_available())
    except ImportError:
        cuda_available = False
    if requested in {"auto", "gpu", "cuda"}:
        if cuda_available:
            return 0, "GPU (CUDA)"
        return "cpu", "CPU (CUDA no disponible)"
    if requested == "cpu":
        return "cpu", "CPU"
    return requested, requested.upper()


def device_diagnostics() -> dict[str, object]:
    """Return actionable CUDA information without raising on CPU machines."""

    details: dict[str, object] = {
        "cuda_available": False,
        "torch_version": "no instalado",
        "torch_cuda": None,
        "gpu_name": None,
        "gpu_memory_gb": None,
    }
    try:
        import torch
    except ImportError:
        return details
    details["torch_version"] = str(torch.__version__)
    details["torch_cuda"] = torch.version.cuda
    details["cuda_available"] = bool(torch.cuda.is_available())
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        details["gpu_name"] = str(properties.name)
        details["gpu_memory_gb"] = round(float(properties.total_memory) / (1024 ** 3), 1)
    return details


def _extract_color_feature(frame: np.ndarray, box: np.ndarray) -> np.ndarray | None:
    """Extract a robust colour feature from the torso area.

    RGB brightness is retained deliberately: a white shirt has very little
    saturation, so a hue-only feature silently discarded it in earlier
    versions and mixed white and coloured teams.
    """

    import cv2

    x1, y1, x2, y2 = [int(v) for v in box]
    height, width = frame.shape[:2]
    x1, x2 = max(0, x1), min(width, x2)
    y1, y2 = max(0, y1), min(height, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    box_height = y2 - y1
    box_width = x2 - x1
    shirt = frame[
        y1 + int(box_height * 0.18): y1 + int(box_height * 0.58),
        x1 + int(box_width * 0.20): x1 + int(box_width * 0.80),
    ]
    if shirt.size == 0:
        return None
    pixels_bgr = shirt.reshape(-1, 3).astype(np.float32)
    hsv = cv2.cvtColor(shirt, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    # Ignore only near-black pixels (shadows/text). Low-saturation pixels must
    # remain because they are the evidence for white and grey kits.
    mask = hsv[:, 2] > 28
    if int(mask.sum()) < 8:
        return None
    selected_hsv = hsv[mask]
    selected_rgb = pixels_bgr[mask][:, ::-1] / 255.0
    rgb = np.median(selected_rgb, axis=0)
    saturation = float(np.median(selected_hsv[:, 1]) / 255.0)
    value = float(np.median(selected_hsv[:, 2]) / 255.0)
    colourful = selected_hsv[:, 1] > 35
    if int(colourful.sum()) >= 8:
        hue = selected_hsv[colourful, 0] / 180.0 * 2 * math.pi
        hue_cos = float(np.cos(hue).mean()) * saturation
        hue_sin = float(np.sin(hue).mean()) * saturation
    else:
        hue_cos = 0.0
        hue_sin = 0.0
    return np.asarray(
        [float(rgb[0]), float(rgb[1]), float(rgb[2]), hue_cos, hue_sin, saturation, value],
        dtype=np.float32,
    )


def _feature_from_hex(colour: str | None) -> np.ndarray | None:
    """Build the same feature used by detections from a UI colour value."""

    if not colour:
        return None
    value = str(colour).strip().lstrip("#")
    if len(value) != 6:
        return None
    try:
        red, green, blue = (int(value[index:index + 2], 16) for index in (0, 2, 4))
    except ValueError:
        return None
    sample = np.full((24, 24, 3), (blue, green, red), dtype=np.uint8)
    return _extract_color_feature(sample, np.asarray([0, 0, 24, 24], dtype=float))


def _grass_contact_score(frame: np.ndarray, x_px: float, y_px: float, box_width: float) -> float:
    """Estimate whether the player's feet touch green playing surface."""

    import cv2

    height, width = frame.shape[:2]
    radius = max(4, int(box_width * 0.35))
    x1, x2 = max(0, int(x_px) - radius), min(width, int(x_px) + radius)
    y1, y2 = max(0, int(y_px) - 3), min(height, int(y_px) + max(5, radius // 2))
    patch = frame[y1:y2, x1:x2]
    if patch.size == 0:
        return 0.0
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    green = (hsv[:, :, 0] >= 25) & (hsv[:, :, 0] <= 100) & (hsv[:, :, 1] >= 25) & (hsv[:, :, 2] >= 20)
    return float(green.mean())


class TeamAssigner:
    """Assign two unsupervised visual clusters to blue and red display teams."""

    def __init__(
        self,
        max_features_per_track: int = 20,
        blue_reference: str | None = None,
        red_reference: str | None = None,
    ):
        self.features: dict[int, list[np.ndarray]] = {}
        self.max_features_per_track = max_features_per_track
        self.centers: np.ndarray | None = None
        blue = _feature_from_hex(blue_reference)
        red = _feature_from_hex(red_reference)
        self.reference_centers = (
            np.asarray([blue, red], dtype=np.float32)
            if blue is not None and red is not None
            else None
        )

    def update(self, track_id: int, frame: np.ndarray, box: np.ndarray) -> None:
        feature = _extract_color_feature(frame, box)
        if feature is not None:
            values = self.features.setdefault(int(track_id), [])
            if len(values) < self.max_features_per_track:
                values.append(feature)

    def finalize(self) -> None:
        if self.reference_centers is not None:
            self.centers = self.reference_centers.copy()
            return
        vectors = []
        for track_id in sorted(self.features):
            values = self.features[track_id]
            if values:
                vectors.append(np.median(np.asarray(values), axis=0))
        if len(vectors) < 2:
            self.centers = np.asarray(vectors, dtype=np.float32) if vectors else None
            return
        data = np.asarray(vectors, dtype=np.float32)
        # Farthest-point initialization is more stable than choosing the first
        # two detections when the opening frames contain only one team.
        first = 0
        second = int(np.argmax(np.linalg.norm(data - data[first], axis=1)))
        centers = np.asarray([data[first], data[second]], dtype=np.float32)
        for _ in range(15):
            labels = np.argmin(((data[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2), axis=1)
            updated = np.asarray(
                [data[labels == index].mean(axis=0) if np.any(labels == index) else centers[index] for index in range(2)],
                dtype=np.float32,
            )
            if np.allclose(updated, centers):
                break
            centers = updated
        self.centers = centers

    def label(self, track_id: int) -> str:
        values = self.features.get(int(track_id), [])
        if self.centers is None or not values:
            return "Sin asignar"
        feature = np.median(np.asarray(values), axis=0)
        index = int(np.argmin(((self.centers - feature[None, :]) ** 2).sum(axis=1)))
        return "Azul" if index == 0 else "Rojo"


def _assign_detected_goalkeepers(
    tracks: pd.DataFrame,
    attack_blue: str,
    attack_red: str,
    halftime_s: float | None,
    switch_ends_at_halftime: bool,
    pitch_length_m: float = 105.0,
) -> pd.DataFrame:
    """Assign detected keepers to the team defending their nearest goal."""

    if tracks.empty or "detected_goalkeeper" not in tracks:
        return tracks
    output = tracks.copy()
    output["goalkeeper_candidate"] = False
    keeper_indexes = output.index[output["detected_goalkeeper"].fillna(False).astype(bool)]
    for index in keeper_indexes:
        row = output.loc[index]
        after_halftime = bool(
            switch_ends_at_halftime
            and halftime_s is not None
            and halftime_s > 0
            and float(row.get("time_s", 0.0)) >= halftime_s
        )
        blue_attack = attack_blue
        red_attack = attack_red
        if after_halftime:
            blue_attack = "-x" if blue_attack == "+x" else "+x"
            red_attack = "-x" if red_attack == "+x" else "+x"
        blue_goal = 0.0 if blue_attack == "+x" else float(pitch_length_m)
        red_goal = 0.0 if red_attack == "+x" else float(pitch_length_m)
        x_m = float(row["x_m"])
        if not np.isfinite(x_m):
            continue
        blue_distance = abs(x_m - blue_goal)
        red_distance = abs(x_m - red_goal)
        output.at[index, "team"] = "Azul" if blue_distance <= red_distance else "Rojo"
        # The class alone is insufficient: a field player can be confused with
        # a goalkeeper. Reserve tactical number 1 only near an end of the pitch.
        output.at[index, "goalkeeper_candidate"] = min(blue_distance, red_distance) <= 25.0
    return output


def _filter_player_detections(detections, class_ids: list[int] | None):
    if class_ids is None or detections.class_id is None:
        return detections
    mask = np.isin(detections.class_id, class_ids)
    return detections[mask]


def _model_class_name(names: object, class_id: int | None) -> str:
    """Resolve Ultralytics names regardless of whether they are a list/dict."""

    if class_id is None:
        return "person"
    if isinstance(names, dict):
        return str(names.get(int(class_id), "person"))
    if isinstance(names, list) and 0 <= int(class_id) < len(names):
        return str(names[int(class_id)])
    return "person"


def _filter_detections_to_playing_surface(
    detections,
    frame: np.ndarray,
    model_names: object,
    transform: PitchTransform,
    min_grass_score: float = MIN_PLAYER_GRASS_SCORE,
):
    """Remove generic-person detections that do not touch the playing surface.

    Officials and the ball are retained here because they may legitimately be
    outside the pitch. Player detections, however, must have a plausible foot
    contact with grass and, after calibration, a plausible field coordinate.
    """

    if detections is None or len(detections.xyxy) == 0:
        return detections
    names = model_names or {}
    keep: list[bool] = []
    for index, box in enumerate(detections.xyxy):
        class_id = int(detections.class_id[index]) if detections.class_id is not None else None
        role = _role_from_class_name(_model_class_name(names, class_id))
        if role != "Jugador":
            keep.append(True)
            continue
        x1, y1, x2, y2 = [float(value) for value in box]
        x_px, y_px = foot_contact_from_box((x1, y1, x2, y2))
        grass_score = _grass_contact_score(frame, x_px, y_px, x2 - x1)
        _x_m, _y_m, on_calibrated_pitch, _coordinate_confidence = transform.project_validated(
            x_px,
            y_px,
        )
        keep.append(grass_score >= float(min_grass_score) and on_calibrated_pitch)
    return detections[np.asarray(keep, dtype=bool)]


def analyze_video(
    video_path: str | Path,
    model_path: str = DEFAULT_MODEL_PATH,
    confidence: float = 0.25,
    sample_stride: int = 2,
    calibration_points: str | list[list[float]] | None = None,
    max_seconds: float | None = None,
    device: str = "auto",
    progress_callback: Callable[[float, str], None] | None = None,
    source_name: str | None = None,
    corrections: CorrectionSet | None = None,
    attack_blue: str = "+x",
    attack_red: str = "-x",
    automatic_calibration: bool = False,
    halftime_s: float | None = None,
    switch_ends_at_halftime: bool = False,
    min_grass_score: float = MIN_PLAYER_GRASS_SCORE,
    team_colour_blue: str | None = None,
    team_colour_red: str | None = None,
    pitch_length_m: float = 105.0,
    pitch_width_m: float = 68.0,
) -> AnalysisResult:
    """Run detection + tracking and return coach-facing tabular analytics."""

    try:
        import cv2
        import supervision as sv
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Faltan dependencias. Ejecuta `python -m pip install -r requirements.txt`."
        ) from exc

    path = str(video_path)
    LOGGER.info("Inicio de análisis video=%s model=%s device=%s stride=%s", path, model_path, device, sample_stride)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"No se pudo abrir el vídeo: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError("El vídeo no contiene una resolución válida.")

    effective_calibration = calibration_points
    calibration_quality = 0.0
    automatic_attempted = False
    if not calibration_points and automatic_calibration:
        automatic_attempted = True
        ok, first_frame = cap.read()
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        if ok:
            detected_points, calibration_quality = estimate_pitch_corners(first_frame)
            if detected_points is not None:
                effective_calibration = detected_points
    transform = build_pitch_transform(
        width,
        height,
        effective_calibration,
        pitch_length_m=pitch_length_m,
        pitch_width_m=pitch_width_m,
    )
    if transform.calibrated:
        calibration_quality = min(calibration_quality, transform.quality) if automatic_attempted else transform.quality
    model = YOLO(model_path)
    class_ids = _model_trackable_class_ids(model)
    device_value, device_label = resolve_device(device)
    tracker = _make_tracker()
    assigner = TeamAssigner(
        blue_reference=team_colour_blue,
        red_reference=team_colour_red,
    )
    records: list[dict[str, object]] = []
    max_frame = total_frames
    if max_seconds is not None and max_seconds > 0:
        max_frame = min(max_frame, int(max_seconds * fps))
    stride = max(1, int(sample_stride))
    frame_index = 0

    try:
        while frame_index < max_frame:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index % stride != 0:
                frame_index += 1
                continue
            result = model.predict(
                frame,
                conf=float(confidence),
                imgsz=960,
                classes=class_ids,
                device=device_value,
                iou=0.50,
                agnostic_nms=True,
                max_det=64,
                verbose=False,
            )[0]
            detections = sv.Detections.from_ultralytics(result)
            detections = _filter_player_detections(detections, class_ids)
            detections = _filter_detections_to_playing_surface(
                detections,
                frame,
                getattr(model, "names", {}),
                transform,
                min_grass_score=min_grass_score,
            )
            tracked = tracker.update_with_detections(detections)
            if tracked.tracker_id is not None:
                for index, track_id in enumerate(tracked.tracker_id):
                    if track_id is None or int(track_id) < 0:
                        continue
                    box = tracked.xyxy[index]
                    x1, y1, x2, y2 = box.astype(float).tolist()
                    x_px, y_px = foot_contact_from_box((x1, y1, x2, y2))
                    x_m, y_m, coordinate_valid, coordinate_confidence = transform.project_validated(x_px, y_px)
                    class_id = int(tracked.class_id[index]) if tracked.class_id is not None else None
                    names = getattr(model, "names", {}) or {}
                    class_name = _model_class_name(names, class_id)
                    role = _role_from_class_name(class_name)
                    detected_goalkeeper = _is_goalkeeper_class(class_name)
                    if role == "Jugador" and not detected_goalkeeper:
                        assigner.update(int(track_id), frame, box)
                    records.append(
                        {
                            "frame": int(frame_index),
                            "time_s": round(frame_index / max(fps, 1.0), 4),
                            "track_id": int(track_id),
                            "class_name": str(class_name),
                            "role": role,
                            "detected_goalkeeper": detected_goalkeeper,
                            "x1_px": round(x1, 2),
                            "y1_px": round(y1, 2),
                            "x2_px": round(x2, 2),
                            "y2_px": round(y2, 2),
                            "x_px": round(x_px, 2),
                            "y_px": round(y_px, 2),
                            "x_m": round(x_m, 4),
                            "y_m": round(y_m, 4),
                            "coordinate_valid": bool(coordinate_valid),
                            "coordinate_confidence": round(float(coordinate_confidence), 4),
                            "confidence": round(float(tracked.confidence[index]) if tracked.confidence is not None else 0.0, 4),
                            "grass_score": round(_grass_contact_score(frame, x_px, y_px, x2 - x1), 4),
                        }
                    )
            frame_index += 1
            if progress_callback and (frame_index == 1 or frame_index % max(stride, 5) == 0):
                progress_callback(min(frame_index / max(max_frame, 1), 1.0), f"Analizando frame {frame_index}/{max_frame}")
    finally:
        cap.release()

    assigner.finalize()
    tracks = pd.DataFrame(records)
    warnings: list[str] = []
    if tracks.empty:
        warnings.append("No se detectaron jugadores. Prueba con un modelo específico de fútbol o baja el umbral.")
    else:
        tracks["team"] = tracks["track_id"].map(assigner.label)
        tracks.loc[tracks["role"] == "Arbitro", "team"] = "Arbitro"
        tracks.loc[tracks["role"] == "Linier", "team"] = "Linier"
        tracks.loc[tracks["role"] == "Balón", "team"] = "Balón"
        tracks = _assign_detected_goalkeepers(
            tracks,
            attack_blue=attack_blue,
            attack_red=attack_red,
            halftime_s=halftime_s,
            switch_ends_at_halftime=switch_ends_at_halftime,
            pitch_length_m=pitch_length_m,
        )
        tracks["zone"] = [
            zone_name(x, y, pitch_length_m, pitch_width_m)
            if bool(valid) and np.isfinite([x, y]).all()
            else "Coordenada no válida"
            for x, y, valid in zip(tracks["x_m"], tracks["y_m"], tracks["coordinate_valid"])
        ]
        if set(tracks["role"]) == {"Jugador"}:
            warnings.append("El modelo solo distingue personas. Usa un detector de fútbol con clases para árbitro, linier y balón.")
        if not transform.calibrated:
            warnings.append("Las coordenadas están normalizadas al encuadre; calibra cuatro esquinas para interpretar metros y distancias.")
            if automatic_attempted:
                warnings.append("La calibración automática no alcanzó confianza suficiente; utiliza la calibración manual.")
        elif not transform.metric_valid:
            warnings.append(
                "La homografía tiene confianza baja; el mapa es orientativo y las distancias en metros están desactivadas."
            )
        if tracks.loc[tracks["role"] == "Jugador", "team"].eq("Sin asignar").any():
            warnings.append("Algunos tracks no tienen suficiente color visible para asignarlos automáticamente a un equipo.")

    tracks = assign_tactical_roster(
        tracks,
        corrections=None,
        attack_blue=attack_blue,
        attack_red=attack_red,
        sample_stride=stride,
        min_grass_score=min_grass_score,
        calibrated=transform.calibrated,
        halftime_s=halftime_s,
        switch_ends_at_halftime=switch_ends_at_halftime,
        pitch_length_m=pitch_length_m,
        pitch_width_m=pitch_width_m,
    )
    tracks = apply_manual_assignments(tracks, corrections or CorrectionSet())
    tracks = stabilize_trajectories(
        tracks,
        calibrated=transform.calibrated,
        calibration_quality=transform.quality,
        config=TrajectoryConfig(
            pitch_length_m=float(pitch_length_m),
            pitch_width_m=float(pitch_width_m),
            max_interpolation_samples=3,
        ),
    )
    roster_errors = validate_roster(tracks)
    if roster_errors:
        warnings.extend(roster_errors[:5])
    summary = build_player_summary(
        tracks,
        fps / stride,
        transform.metric_valid,
        pitch_length_m=pitch_length_m,
        pitch_width_m=pitch_width_m,
    )
    correction_set = corrections or CorrectionSet()
    line_frames = [
        build_defensive_line_metrics(
            tracks,
            selection,
            calibrated=transform.metric_valid,
            pitch_length_m=pitch_length_m,
            pitch_width_m=pitch_width_m,
            base_attack_direction=attack_blue if selection.team == "Azul" else attack_red,
            halftime_s=halftime_s,
            switch_ends_at_halftime=switch_ends_at_halftime,
        )
        for selection in correction_set.defensive_lines
    ]
    line_metrics = (
        pd.concat([frame for frame in line_frames if not frame.empty], ignore_index=True)
        if any(not frame.empty for frame in line_frames)
        else pd.DataFrame(columns=METRIC_COLUMNS)
    )
    analysis_result = AnalysisResult(
        tracks=tracks,
        player_summary=summary,
        line_metrics=line_metrics,
        fps=fps,
        total_frames=max_frame,
        width=width,
        height=height,
        sample_stride=stride,
        calibrated=transform.metric_valid,
        calibration_quality=calibration_quality if transform.calibrated else 0.0,
        homography=transform.matrix.tolist() if transform.matrix is not None else None,
        pitch_length_m=float(pitch_length_m),
        pitch_width_m=float(pitch_width_m),
        device=device_label,
        source_name=source_name or Path(path).name,
        warnings=warnings,
    )
    LOGGER.info(
        "Fin de análisis source=%s observations=%s frames=%s calibrated=%s device=%s warnings=%s",
        analysis_result.source_name,
        len(analysis_result.tracks),
        analysis_result.total_frames,
        analysis_result.calibrated,
        analysis_result.device,
        len(analysis_result.warnings),
    )
    return analysis_result


def result_json(result: AnalysisResult) -> str:
    """Serialize the analysis metadata and tables for portability."""

    payload = {
        "source_name": result.source_name,
        "fps": result.fps,
        "total_frames": result.total_frames,
        "width": result.width,
        "height": result.height,
        "sample_stride": result.sample_stride,
        "calibrated": result.calibrated,
        "calibration_quality": getattr(result, "calibration_quality", 0.0),
        "homography": getattr(result, "homography", None),
        "pitch_length_m": getattr(result, "pitch_length_m", 105.0),
        "pitch_width_m": getattr(result, "pitch_width_m", 68.0),
        "device": getattr(result, "device", "CPU"),
        "warnings": result.warnings,
        "tracks": result.tracks.to_dict(orient="records"),
        "player_summary": result.player_summary.to_dict(orient="records"),
        "line_metrics": result.line_metrics.to_dict(orient="records"),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2, default=str)
