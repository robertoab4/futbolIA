import numpy as np
import pandas as pd
import pytest

from football_analytics.assignments import assign_tactical_roster, validate_roster
from football_analytics.ball_zones import (
    BallZoneInterval,
    build_ball_zone_timeline,
    filter_tracks_by_ball_zone,
    load_ball_intervals,
    save_ball_intervals,
)
from football_analytics.corrections import CorrectionSet, PlayerCorrection
from football_analytics.geometry import build_pitch_transform, estimate_pitch_corners, zone_name
from football_analytics.manual_annotation import build_manual_annotation_html
from football_analytics.measurements import (
    build_quick_measurements,
    euclidean_distance,
    player_to_boundary,
    player_to_player,
)
from football_analytics.metrics import build_player_summary
from football_analytics.pipeline import (
    TeamAssigner,
    _assign_detected_goalkeepers,
    _extract_color_feature,
)
from football_analytics.storage import build_position_export


def raw_roster(count: int = 15) -> pd.DataFrame:
    rows = []
    for frame in range(3):
        for team_index, team in enumerate(("Azul", "Rojo")):
            for index in range(count):
                rows.append({
                    "frame": frame,
                    "time_s": frame / 25,
                    "track_id": team_index * 100 + index + 1,
                    "team": team,
                    "role": "Jugador",
                    "x_m": (4 + index * 6 if team == "Azul" else 101 - index * 6) + frame * 0.1,
                    "y_m": 3 + (index % 11) * 5.5,
                    "confidence": 0.95 - index * 0.01,
                    "grass_score": 0.9,
                })
    return pd.DataFrame(rows)


def test_roster_unique_numbers_and_no_automatic_field_roles():
    assigned = assign_tactical_roster(raw_roster())
    assert not validate_roster(assigned)
    for (_, _), group in assigned.groupby(["frame", "team"]):
        assert len(group) == 11
        assert set(group["slot_number"].astype(int)) == set(range(1, 12))
        assert set(group["tactical_role"]) == {"Desconocido"}


def test_manual_position_overrides_unknown_role():
    corrections = CorrectionSet(players=[
        PlayerCorrection(
            track_id=2,
            team="Azul",
            number=4,
            tactical_position="Central derecho",
            locked=True,
        )
    ])
    assigned = assign_tactical_roster(raw_roster(count=11), corrections=corrections)
    player = assigned[assigned["track_id"].eq(2)]
    assert set(player["tactical_position"]) == {"Central derecho"}
    assert set(player["tactical_role"]) == {"Defensa"}
    assert set(player["slot_number"].astype(int)) == {4}


def test_missing_players_remain_missing_and_export_has_null_out_of_frame_rows():
    assigned = assign_tactical_roster(raw_roster(count=4))
    assert assigned.groupby(["frame", "team"]).size().max() == 4
    exported = build_position_export(assigned)
    missing = exported[exported["status"].eq("out_of_frame")]
    assert not missing.empty
    assert missing["x_m"].isna().all() and missing["y_m"].isna().all()


def test_metric_distances_require_calibration_and_configurable_pitch():
    rows = pd.DataFrame([{"x_m": 0.0, "y_m": 0.0}, {"x_m": 3.0, "y_m": 4.0}])
    assert euclidean_distance((0, 0), (3, 4)) == 5
    assert player_to_player(rows.iloc[0], rows.iloc[1], True).distance_m == 5
    assert player_to_boundary(
        pd.Series({"x_m": 97.0, "y_m": 30.0}),
        "goal_right",
        True,
        pitch_length_m=100.0,
        pitch_width_m=64.0,
    ).distance_m == 3
    with pytest.raises(ValueError):
        player_to_player(rows.iloc[0], rows.iloc[1], False)


def test_summary_and_geometry_only_quick_metrics():
    assigned = assign_tactical_roster(raw_roster(count=6))
    assigned["coordinate_valid"] = True
    summary = build_player_summary(assigned, fps=25.0, calibrated=True)
    assert not summary.empty
    quick = build_quick_measurements(assigned, calibrated=True)
    assert {"anchura_equipo", "longitud_equipo"}.issubset(set(quick["metric"]))
    assert "anchura_defensiva" not in set(quick["metric"])
    assert build_quick_measurements(assigned, calibrated=False).empty


def test_zone_and_conservative_automatic_calibration():
    assert zone_name(5, 5).startswith("Defensivo")
    import cv2

    frame = np.zeros((400, 600, 3), dtype=np.uint8)
    cv2.fillConvexPoly(frame, np.array([[5, 5], [595, 5], [595, 395], [5, 395]], dtype=np.int32), (30, 150, 30))
    points, quality = estimate_pitch_corners(frame)
    assert points is not None and quality >= 0.70
    assert estimate_pitch_corners(np.zeros_like(frame))[0] is None


def test_manual_annotation_exports_detector_classes():
    html = build_manual_annotation_html(np.zeros((90, 160, 3), dtype=np.uint8), "frame_001", 1.5)
    assert 'id="canvas" width="160" height="90"' in html
    assert '"player", "goalkeeper", "referee", "assistant_referee", "ball"' in html


def test_ball_manual_intervals_and_filtering(tmp_path):
    intervals = [BallZoneInterval(0.0, 1.5, "Izquierda")]
    path = save_ball_intervals(tmp_path / "ball.json", intervals)
    assert load_ball_intervals(path) == intervals
    tracks = raw_roster(count=2)
    timeline = build_ball_zone_timeline(tracks, intervals)
    assert set(timeline["source"]) == {"manual"}
    filtered = filter_tracks_by_ball_zone(tracks, timeline, "Izquierda")
    assert set(filtered["frame"]) == set(timeline["frame"])


def test_shirt_colour_features_separate_white_and_green():
    white = np.full((100, 60, 3), (245, 245, 245), dtype=np.uint8)
    green = np.full((100, 60, 3), (35, 150, 45), dtype=np.uint8)
    box = np.asarray([0, 0, 60, 100], dtype=float)
    assert np.linalg.norm(_extract_color_feature(white, box) - _extract_color_feature(green, box)) > 0.5
    assigner = TeamAssigner(blue_reference="#F5F5F5", red_reference="#23962D")
    assigner.update(10, white, box)
    assigner.update(20, green, box)
    assigner.finalize()
    assert assigner.label(10) == "Azul" and assigner.label(20) == "Rojo"


def test_detected_goalkeepers_use_configured_nearest_goal():
    rows = pd.DataFrame([
        {"time_s": 0.0, "x_m": 3.0, "detected_goalkeeper": True, "team": "Sin asignar"},
        {"time_s": 0.0, "x_m": 97.0, "detected_goalkeeper": True, "team": "Sin asignar"},
    ])
    assigned = _assign_detected_goalkeepers(
        rows,
        attack_blue="+x",
        attack_red="-x",
        halftime_s=None,
        switch_ends_at_halftime=False,
        pitch_length_m=100.0,
    )
    assert list(assigned["team"]) == ["Azul", "Rojo"]
    assert assigned["goalkeeper_candidate"].all()


def test_configurable_homography_maps_centre():
    transform = build_pitch_transform(
        200,
        100,
        [[0, 0], [200, 0], [200, 100], [0, 100]],
        pitch_length_m=100.0,
        pitch_width_m=64.0,
    )
    assert transform.metric_valid
    assert np.allclose(transform.project(100, 50), (50.0, 32.0), atol=0.01)
