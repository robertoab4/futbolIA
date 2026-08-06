"""Persistent analysis cache, correction paths and coach-facing exports."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from .club import team_directory, team_name, team_slug
from .pipeline import AnalysisResult, result_json
from .measurements import build_quick_measurements


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = PROJECT_ROOT / "outputs"
CACHE_ROOT = PROJECT_ROOT / ".analysis_cache"


def _safe_name(value: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return clean or "video"


def video_fingerprint(path: str | Path) -> str:
    source = Path(path).resolve()
    stat = source.stat()
    digest = hashlib.sha256()
    digest.update(str(source).lower().encode("utf-8"))
    digest.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode("ascii"))
    with source.open("rb") as stream:
        digest.update(stream.read(1024 * 1024))
        if stat.st_size > 1024 * 1024:
            stream.seek(max(0, stat.st_size - 1024 * 1024))
            digest.update(stream.read(1024 * 1024))
    return digest.hexdigest()[:20]


def analysis_key(video_path: str | Path, configuration: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    digest.update(video_fingerprint(video_path).encode("ascii"))
    digest.update(json.dumps(configuration, sort_keys=True, ensure_ascii=True, default=str).encode("utf-8"))
    return digest.hexdigest()[:24]


def output_directory(video_path: str | Path, key: str | None = None, team: str | None = None) -> Path:
    source = Path(video_path)
    suffix = f"_{key[:8]}" if key else ""
    base = team_directory(team, "analisis") if team else OUTPUT_ROOT
    target = base / f"{_safe_name(source.stem)}{suffix}"
    target.mkdir(parents=True, exist_ok=True)
    return target


def correction_path(video_path: str | Path, team: str | None = None) -> Path:
    key = video_fingerprint(video_path)
    target = output_directory(video_path, team=team)
    return target / f"correcciones_{key}.json"


def calibration_path(video_path: str | Path, team: str | None = None) -> Path:
    key = video_fingerprint(video_path)
    return output_directory(video_path, team=team) / f"calibracion_{key}.json"


def ball_intervals_path(video_path: str | Path, team: str | None = None) -> Path:
    key = video_fingerprint(video_path)
    return output_directory(video_path, team=team) / f"zonas_balon_{key}.json"


def save_calibration(
    video_path: str | Path,
    points_json: str,
    team: str | None = None,
    pitch_length_m: float = 105.0,
    pitch_width_m: float = 68.0,
) -> Path:
    from .geometry import parse_calibration_correspondences

    correspondences = parse_calibration_correspondences(
        points_json,
        pitch_length_m=pitch_length_m,
        pitch_width_m=pitch_width_m,
    )
    if correspondences is None:
        raise ValueError("No hay puntos de calibración que guardar.")
    image_points, field_points = correspondences
    target = calibration_path(video_path, team=team)
    target.write_text(
        json.dumps({
            "method": "manual",
            "quality": 1.0,
            "pitch_length_m": float(pitch_length_m),
            "pitch_width_m": float(pitch_width_m),
            "image_points": image_points,
            "field_points": field_points,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return target


def load_calibration(video_path: str | Path, team: str | None = None) -> str | None:
    source = calibration_path(video_path, team=team)
    if not source.is_file():
        return None
    payload = json.loads(source.read_text(encoding="utf-8"))
    if payload.get("image_points") and payload.get("field_points"):
        return json.dumps({
            "image_points": payload["image_points"],
            "field_points": payload["field_points"],
        }, ensure_ascii=False)
    points = payload.get("points")
    return json.dumps(points, ensure_ascii=False) if points else None


def _cache_directory(key: str, team: str | None = None) -> Path:
    base = CACHE_ROOT / team_slug(team) if team else CACHE_ROOT
    return base / key


def save_analysis_cache(key: str, result: AnalysisResult, team: str | None = None) -> Path:
    target = _cache_directory(key, team=team)
    target.mkdir(parents=True, exist_ok=True)
    result.tracks.to_pickle(target / "tracks.pkl")
    result.player_summary.to_pickle(target / "player_summary.pkl")
    result.line_metrics.to_pickle(target / "line_metrics.pkl")
    metadata = {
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
        "device": result.device,
        "source_name": result.source_name,
        "club_team": team_name(team) if team else None,
        "warnings": result.warnings,
    }
    (target / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def load_analysis_cache(key: str, team: str | None = None) -> AnalysisResult | None:
    source = _cache_directory(key, team=team)
    metadata_path = source / "metadata.json"
    required = [source / "tracks.pkl", source / "player_summary.pkl", source / "line_metrics.pkl", metadata_path]
    if not all(path.is_file() for path in required):
        return None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return AnalysisResult(
        tracks=pd.read_pickle(source / "tracks.pkl"),
        player_summary=pd.read_pickle(source / "player_summary.pkl"),
        line_metrics=pd.read_pickle(source / "line_metrics.pkl"),
        fps=float(metadata["fps"]),
        total_frames=int(metadata["total_frames"]),
        width=int(metadata["width"]),
        height=int(metadata["height"]),
        sample_stride=int(metadata["sample_stride"]),
        calibrated=bool(metadata["calibrated"]),
        calibration_quality=float(metadata.get("calibration_quality", 0.0)),
        homography=metadata.get("homography"),
        pitch_length_m=float(metadata.get("pitch_length_m", 105.0)),
        pitch_width_m=float(metadata.get("pitch_width_m", 68.0)),
        device=str(metadata.get("device", "CPU")),
        source_name=str(metadata.get("source_name", "video")),
        warnings=list(metadata.get("warnings", [])),
    )


def export_analysis_bundle(
    result: AnalysisResult,
    video_path: str | Path,
    key: str | None = None,
    team: str | None = None,
) -> dict[str, Path]:
    target = output_directory(video_path, key, team=team)
    files = {
        "positions_csv": target / "posiciones.csv",
        "summary_csv": target / "resumen_jugadores.csv",
        "lines_csv": target / "mediciones_lineas.csv",
        "measurements_csv": target / "mediciones.csv",
        "analysis_json": target / "analisis.json",
    }
    positions = build_position_export(result.tracks)
    positions.to_csv(files["positions_csv"], index=False, encoding="utf-8-sig")
    result.player_summary.to_csv(files["summary_csv"], index=False, encoding="utf-8-sig")
    result.line_metrics.to_csv(files["lines_csv"], index=False, encoding="utf-8-sig")
    build_quick_measurements(
        result.tracks,
        result.calibrated,
        pitch_length_m=result.pitch_length_m,
        pitch_width_m=result.pitch_width_m,
    ).to_csv(
        files["measurements_csv"], index=False, encoding="utf-8-sig"
    )
    payload = json.loads(result_json(result))
    if team:
        payload["club_team"] = team_name(team)
        payload["club_team_slug"] = team_slug(team)
    payload["tracks"] = positions.where(pd.notna(positions), None).to_dict(orient="records")
    files["analysis_json"].write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return files


def build_position_export(tracks: pd.DataFrame) -> pd.DataFrame:
    """Add explicit out-of-frame roster states without affecting visual data."""

    if tracks.empty:
        return tracks.copy()
    players = tracks[tracks["role"].eq("Jugador")].copy()
    non_players = tracks[~tracks["role"].eq("Jugador")].copy()
    frames = tracks.groupby("frame", as_index=False)["time_s"].first()
    role_lookup = (
        players.dropna(subset=["slot_number"])
        .sort_values("frame")
        .groupby(["team", "slot_number"])["tactical_role"]
        .last()
        .to_dict()
    )
    existing = {
        (int(row.frame), str(row.team), int(row.slot_number))
        for row in players.dropna(subset=["slot_number"]).itertuples()
    }
    missing: list[dict[str, object]] = []
    for frame_row in frames.itertuples(index=False):
        for team in ("Azul", "Rojo"):
            for slot in range(1, 12):
                key = (int(frame_row.frame), team, slot)
                if key in existing:
                    continue
                missing.append({
                    "frame": int(frame_row.frame),
                    "time_s": float(frame_row.time_s),
                    "track_id": None,
                    "internal_id": f"{team}-{slot}",
                    "team": team,
                    "role": "Jugador",
                    "tactical_role": role_lookup.get((team, slot), "Portero" if slot == 1 else "Desconocido"),
                    "slot_number": slot,
                    "display_label": str(slot),
                    "class_name": "out_of_frame",
                    "confidence": 0.0,
                    "status": "out_of_frame",
                    "inferred": False,
                    "x1_px": None, "y1_px": None, "x2_px": None, "y2_px": None,
                    "x_px": None, "y_px": None, "x_m": None, "y_m": None,
                })
    output = pd.concat([players, pd.DataFrame(missing), non_players], ignore_index=True, sort=False)
    return output.sort_values(["frame", "team", "slot_number", "track_id"], na_position="last").reset_index(drop=True)
