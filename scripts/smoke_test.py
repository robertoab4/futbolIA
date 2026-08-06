"""Run the real detector/tracker/export path against a local sample video."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from football_analytics.assignments import validate_roster
from football_analytics.club import ensure_club_workspace
from football_analytics.interactive_video import build_interactive_video_html, prepare_static_video
from football_analytics.heatmaps import export_heatmap_png, valid_heatmap_positions
from football_analytics.pipeline import analyze_video
from football_analytics.storage import export_analysis_bundle, output_directory
from football_analytics.video_overlay import render_annotated_video


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--render-seconds", type=float, default=3.0)
    parser.add_argument("--calibration", default=None, help="JSON de cuatro esquinas o correspondencias.")
    parser.add_argument("--include-map", action="store_true")
    parser.add_argument("--team", default=None, help="Categoría del club para guardar el smoke test (ej.: juvenil).")
    args = parser.parse_args()
    if args.team:
        ensure_club_workspace([args.team])

    result = analyze_video(
        args.video,
        device=args.device,
        max_seconds=args.seconds,
        sample_stride=2,
        source_name=args.video.name,
        calibration_points=args.calibration,
    )
    errors = validate_roster(result.tracks)
    if errors:
        raise AssertionError("\n".join(errors))
    target = output_directory(args.video, "smoke", team=args.team)
    files = export_analysis_bundle(result, args.video, "smoke", team=args.team)
    _, video_url = prepare_static_video(args.video)
    (target / "reproductor_interactivo.html").write_text(
        build_interactive_video_html(
            result.tracks,
            video_url,
            result.fps,
            result.calibrated,
            homography=result.homography,
        ),
        encoding="utf-8",
    )
    annotated = target / "smoke_anotado.mp4"
    render_annotated_video(
        args.video,
        result.tracks,
        annotated,
        result.fps,
        result.sample_stride,
        calibrated=result.calibrated,
        max_frames=min(result.total_frames, int(args.render_seconds * result.fps)),
        include_map=args.include_map,
    )
    heatmap_path = None
    if result.calibrated:
        positions = valid_heatmap_positions(result.tracks, calibrated=True)
        heatmap_path = export_heatmap_png(positions, target / "smoke_heatmap.png", normalize_by_visible_time=True)
    players = result.tracks[result.tracks["role"].eq("Jugador")]
    counts = players.groupby(["frame", "team"]).size() if not players.empty else []
    print(json.dumps({
        "device": result.device,
        "frames": result.total_frames,
        "observations": len(result.tracks),
        "maximum_players_per_team_frame": int(counts.max()) if len(counts) else 0,
        "roster_errors": errors,
        "calibrated": result.calibrated,
        "calibration_quality": result.calibration_quality,
        "annotated_video": str(annotated.resolve()),
        "heatmap": str(heatmap_path.resolve()) if heatmap_path else None,
        "exports": {key: str(path.resolve()) for key, path in files.items()},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
