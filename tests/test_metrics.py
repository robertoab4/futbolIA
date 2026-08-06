import numpy as np
import pandas as pd

from football_analytics.ball_zones import (
    BallZoneInterval,
    build_ball_zone_timeline,
    filter_tracks_by_ball_zone,
    load_ball_intervals,
    save_ball_intervals,
)
from football_analytics.geometry import (
    build_pitch_transform,
    estimate_pitch_corners,
    parse_calibration,
    zone_name,
)
from football_analytics.heatmaps import export_heatmap_png, heatmap_matrix, valid_heatmap_positions
from football_analytics.animated_pitch import build_animated_pitch_html
from football_analytics.assignments import assign_tactical_roster, interpolate_short_gaps, validate_roster
from football_analytics.corrections import (
    CorrectionSet,
    PlayerCorrection,
    build_role_correction_export,
    load_corrections,
    save_corrections,
)
from football_analytics.measurements import build_quick_measurements, euclidean_distance, player_to_boundary, player_to_player
from football_analytics.metrics import build_heatmap, build_line_metrics, build_line_snapshot, build_player_summary
from football_analytics.tactics import build_tactical_lines, lateral_order, nearest_frame, smooth_roles
from football_analytics.storage import build_position_export
from football_analytics.manual_annotation import build_manual_annotation_html
from football_analytics.pipeline import (
    TeamAssigner,
    _assign_detected_goalkeepers,
    _extract_color_feature,
)


def sample_tracks() -> pd.DataFrame:
    rows = []
    for frame in range(4):
        for track_id, team, x, y in [
            (1, "Azul", 10 + frame, 10),
            (2, "Azul", 12 + frame, 20),
            (3, "Azul", 15 + frame, 30),
            (4, "Azul", 40 + frame, 15),
            (5, "Azul", 42 + frame, 25),
            (6, "Azul", 45 + frame, 35),
        ]:
            rows.append({"frame": frame, "time_s": float(frame), "track_id": track_id, "team": team, "x_m": x, "y_m": y})
    return pd.DataFrame(rows)


def test_parse_and_build_transform():
    points = parse_calibration("[[0,0],[100,0],[100,100],[0,100]]")
    assert points == [[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]]
    transform = build_pitch_transform(100, 100, points)
    x, y = transform.project(50, 50)
    assert transform.calibrated
    assert np.isclose(x, 52.5, atol=0.2)
    assert np.isclose(y, 34.0, atol=0.2)


def test_zone_and_heatmap():
    assert zone_name(5, 5).startswith("Defensivo")
    tracks = sample_tracks()
    heatmap, x_edges, y_edges = build_heatmap(tracks, track_id=1)
    assert heatmap.sum() == 4
    assert len(x_edges) == 43
    assert len(y_edges) == 28


def test_summary_and_line_metrics():
    tracks = sample_tracks()
    summary = build_player_summary(tracks, fps=1.0, calibrated=True)
    assert len(summary) == 6
    assert summary.loc[summary["track_id"] == 1, "distance_m"].iloc[0] > 0
    lines = build_line_metrics(tracks, min_players=6)
    assert len(lines) >= 1
    assert lines.iloc[0]["distance_1_2_m"] >= 0


def test_connected_line_snapshot():
    tracks = sample_tracks()
    snapshot = build_line_snapshot(tracks, time_s=0.0, num_lines=3)
    assert len(set(snapshot["line_number"])) >= 2
    assert snapshot["track_id"].nunique() == 6


def test_animated_pitch_contains_controls_and_data():
    tracks = sample_tracks()
    tracks["confidence"] = 0.8
    html = build_animated_pitch_html(tracks, fps=2.0, duration_s=2.0)
    assert "id=\"play\"" in html
    assert "id=\"speed\"" in html
    assert "id=\"measureMode\"" not in html  # The standalone map keeps pair selection only.
    assert "const DATA=" in html
    assert "track_id" in html
    assert "function drawLines(){tacticalLines.innerHTML='';const rows" in html
    assert "function annotateRoleLabels()" in html


def test_role_correction_export_contains_only_corrected_tracks():
    tracks = sample_tracks()
    tracks["role"] = "Jugador"
    tracks["status"] = "visible"
    corrections = CorrectionSet(players=[
        PlayerCorrection(track_id=1, team="Azul", number=2, tactical_role="Defensa", locked=True),
    ])
    exported = build_role_correction_export(tracks, corrections)
    assert set(exported["track_id"]) == {1}
    assert set(exported["corrected_role"]) == {"Defensa"}


def test_interactive_video_exposes_measurement_modes():
    from football_analytics.interactive_video import build_interactive_video_html

    tracks = sample_tracks()
    tracks["role"] = "Jugador"
    tracks["confidence"] = 0.8
    html = build_interactive_video_html(tracks, "/app/static/media/test.mp4", 25.0, True)
    for value in ("players", "goal_left", "touch_top", "point", "def_mid", "mid_att"):
        assert f'value="{value}"' in html
    assert 'id="timeline"' in html
    assert "target>frames[frames.length-1]+FRAME_STEP" in html
    assert "No se pudo reproducir:" in html
    assert "r.role==='Balón'" in html
    assert "function videoRect()" in html
    assert "hold=Math.max" not in html


def test_manual_annotation_exports_yolo_classes_and_canvas():
    import numpy as np

    html = build_manual_annotation_html(np.zeros((90, 160, 3), dtype=np.uint8), "frame_001", 1.5)
    assert 'id="canvas" width="160" height="90"' in html
    assert '"player", "goalkeeper", "referee", "assistant_referee", "ball"' in html
    assert "downloadLabels" in html


def test_player_distance_ignores_tracker_identity_jumps():
    tracks = pd.DataFrame([
        {"frame": 0, "time_s": 0.0, "track_id": 10, "team": "Azul", "slot_number": 2, "role": "Jugador", "status": "visible", "x_m": 10.0, "y_m": 20.0},
        {"frame": 1, "time_s": 0.1, "track_id": 10, "team": "Azul", "slot_number": 2, "role": "Jugador", "status": "visible", "x_m": 11.0, "y_m": 20.0},
        {"frame": 2, "time_s": 0.2, "track_id": 99, "team": "Azul", "slot_number": 2, "role": "Jugador", "status": "visible", "x_m": 90.0, "y_m": 20.0},
        {"frame": 3, "time_s": 0.3, "track_id": 99, "team": "Azul", "slot_number": 2, "role": "Jugador", "status": "visible", "x_m": 91.0, "y_m": 20.0},
    ])
    summary = build_player_summary(tracks, fps=10.0, calibrated=True)
    assert summary.iloc[0]["distance_m"] == 2.0
    assert summary.iloc[0]["max_speed_kmh"] == 36.0


def raw_roster(count: int = 15) -> pd.DataFrame:
    rows = []
    for frame in range(3):
        for team_index, team in enumerate(("Azul", "Rojo")):
            for index in range(count):
                x = 4 + index * 6 if team == "Azul" else 101 - index * 6
                rows.append({
                    "frame": frame,
                    "time_s": frame / 25,
                    "track_id": team_index * 100 + index + 1,
                    "team": team,
                    "role": "Jugador",
                    "x_m": x + frame * 0.1,
                    "y_m": 3 + (index % 11) * 5.5,
                    "confidence": 0.95 - index * 0.01,
                })
    return pd.DataFrame(rows)


def test_automatic_formation_creates_three_stable_lines():
    assigned = assign_tactical_roster(
        raw_roster(count=11),
        formation_blue="Automática",
        formation_red="Automática",
        attack_blue="+x",
        attack_red="-x",
    )
    for team in ("Azul", "Rojo"):
        roles = set(assigned.loc[assigned["team"].eq(team), "tactical_role"])
        assert {"Portero", "Defensa", "Centrocampista", "Delantero"}.issubset(roles)


def test_roster_has_unique_1_to_11_and_never_invents_players():
    assigned = assign_tactical_roster(raw_roster())
    assert not validate_roster(assigned)
    for (_, _), group in assigned.groupby(["frame", "team"]):
        assert len(group) == 11
        assert group["slot_number"].nunique() == 11
        assert set(group["slot_number"].astype(int)) == set(range(1, 12))
        keeper = group[group["tactical_role"].eq("Portero")]
        assert set(keeper["slot_number"].astype(int)) == {1}
        assert not group["inferred"].any()


def test_missing_players_remain_missing():
    assigned = assign_tactical_roster(raw_roster(count=4))
    assert assigned.groupby(["frame", "team"]).size().max() == 4


def test_distances_require_calibration():
    rows = pd.DataFrame([{"x_m": 0.0, "y_m": 0.0}, {"x_m": 3.0, "y_m": 4.0}])
    assert euclidean_distance((0, 0), (3, 4)) == 5
    assert player_to_player(rows.iloc[0], rows.iloc[1], True).distance_m == 5
    assert player_to_boundary(pd.Series({"x_m": 3, "y_m": 4}), "goal_left", True).distance_m == 3
    try:
        player_to_player(rows.iloc[0], rows.iloc[1], False)
        assert False, "Una distancia no calibrada no debe mostrarse."
    except ValueError:
        pass


def test_lateral_order_and_tactical_lines():
    assigned = assign_tactical_roster(raw_roster(count=11))
    frame = assigned[assigned["frame"].eq(0)]
    defenders = frame[(frame["team"].eq("Azul")) & (frame["tactical_role"].eq("Defensa"))]
    ordered = lateral_order(defenders.sample(frac=1, random_state=1))
    assert ordered["y_m"].is_monotonic_increasing
    lines = build_tactical_lines(assigned, 0.0)
    assert not lines.empty
    assert lines.groupby(["team", "tactical_role"]).size().min() >= 2


def test_role_smoothing_and_temporal_sync():
    assigned = assign_tactical_roster(raw_roster(count=11))
    mask = assigned["slot_number"].eq(2) & assigned["team"].eq("Azul")
    indexes = assigned[mask].sort_values("frame").index
    if len(indexes) >= 3:
        assigned.loc[indexes[1], "tactical_role"] = "Delantero"
        smoothed = smooth_roles(assigned, window=3)
        assert smoothed.loc[indexes[1], "tactical_role"] == "Defensa"
    assert nearest_frame(assigned, 1.0 / 25) == 1


def test_manual_corrections_roundtrip(tmp_path):
    path = tmp_path / "corrections.json"
    corrections = CorrectionSet(
        video_key="abc",
        players=[PlayerCorrection(7, "Azul", 1, "Portero", True, None, True)],
    )
    save_corrections(path, corrections)
    loaded = load_corrections(path)
    assert loaded.players[0].track_id == 7
    assert loaded.players[0].number == 1
    assert loaded.players[0].locked


def test_heatmap_export_uses_only_valid_metric_positions(tmp_path):
    tracks = raw_roster(count=4)
    tracks["status"] = "visible"
    tracks["inferred"] = False
    valid = valid_heatmap_positions(tracks, calibrated=True, team="Azul")
    assert not valid.empty
    target = export_heatmap_png(valid, tmp_path / "heatmap.png")
    assert target.is_file()
    try:
        valid_heatmap_positions(tracks, calibrated=False)
        assert False, "No debe exportar un mapa métrico sin calibración."
    except ValueError:
        pass


def test_automatic_calibration_is_conservative():
    import cv2

    frame = np.zeros((400, 600, 3), dtype=np.uint8)
    polygon = np.array([[5, 5], [595, 5], [595, 395], [5, 395]], dtype=np.int32)
    cv2.fillConvexPoly(frame, polygon, (30, 150, 30))
    points, quality = estimate_pitch_corners(frame)
    assert points is not None
    assert quality >= 0.70
    blank_points, blank_quality = estimate_pitch_corners(np.zeros_like(frame))
    assert blank_points is None


def test_homography_accepts_known_field_correspondences():
    payload = {
        "image_points": [[0, 0], [200, 0], [200, 100], [0, 100], [100, 50]],
        "field_points": [[0, 0], [105, 0], [105, 68], [0, 68], [52.5, 34]],
    }
    transform = build_pitch_transform(200, 100, payload)
    assert transform.calibrated
    assert transform.quality > 0.99
    assert np.allclose(transform.project(100, 50), (52.5, 34), atol=0.01)


def test_short_interpolation_is_bounded_and_marked():
    rows = pd.DataFrame([
        {"frame": 0, "time_s": 0.0, "track_id": 1, "internal_id": 1, "team": "Azul", "role": "Jugador", "slot_number": 2, "x_m": 10.0, "y_m": 10.0, "confidence": 0.8, "status": "visible", "inferred": False},
        {"frame": 4, "time_s": 0.16, "track_id": 1, "internal_id": 1, "team": "Azul", "role": "Jugador", "slot_number": 2, "x_m": 14.0, "y_m": 14.0, "confidence": 0.8, "status": "visible", "inferred": False},
    ])
    result = interpolate_short_gaps(rows, sample_stride=1, max_missing_samples=3)
    assert set(result["frame"]) == {0, 1, 2, 3, 4}
    estimated = result[result["status"].eq("interpolated")]
    assert len(estimated) == 3
    assert estimated["inferred"].all()
    assert result["frame"].min() == 0 and result["frame"].max() == 4


def test_uncalibrated_roles_are_classified_and_halftime_flips_direction():
    source = raw_roster(count=11)
    source.loc[source["frame"].eq(0), "time_s"] = 0.0
    source.loc[source["frame"].eq(1), "time_s"] = 10.0
    source.loc[source["frame"].eq(2), "time_s"] = 20.0
    assigned = assign_tactical_roster(
        source,
        calibrated=False,
        halftime_s=15.0,
        switch_ends_at_halftime=True,
    )
    field_players = assigned[assigned["slot_number"].ne(1)]
    assert {"Defensa", "Centrocampista", "Delantero"}.issubset(set(field_players["tactical_role"]))
    assert not build_tactical_lines(assigned, 0.0).empty
    blue = assigned[assigned["team"].eq("Azul")]
    assert set(blue[blue["frame"].lt(2)]["attack_direction"]) == {"+x"}
    assert set(blue[blue["frame"].eq(2)]["attack_direction"]) == {"-x"}


def test_heatmap_time_normalization():
    positions = pd.DataFrame({
        "time_s": [0.0, 1.0],
        "x_m": [10.0, 10.0],
        "y_m": [10.0, 10.0],
    })
    raw = heatmap_matrix(positions, bins_x=2, bins_y=2, normalize_by_visible_time=False)
    normalized = heatmap_matrix(positions, bins_x=2, bins_y=2, normalize_by_visible_time=True)
    assert raw.max() == 2.0
    assert normalized.max() == 1.0


def test_ball_manual_intervals_and_filtering(tmp_path):
    intervals = [BallZoneInterval(0.0, 1.5, "Izquierda")]
    path = save_ball_intervals(tmp_path / "ball.json", intervals)
    assert load_ball_intervals(path) == intervals
    tracks = raw_roster(count=2)
    timeline = build_ball_zone_timeline(tracks, intervals)
    assert not timeline.empty
    assert set(timeline["source"]) == {"manual"}
    filtered = filter_tracks_by_ball_zone(tracks, timeline, "Izquierda")
    assert set(filtered["frame"]) == set(timeline["frame"])


def test_quick_measurements_export_calibrated_only():
    assigned = assign_tactical_roster(raw_roster(count=11), calibrated=True)
    metrics = build_quick_measurements(assigned, calibrated=True)
    assert {"anchura_equipo", "longitud_equipo"}.issubset(set(metrics["metric"]))
    assert metrics["distance_estimated_m"].ge(0).all()
    assert build_quick_measurements(assigned, calibrated=False).empty


def test_summary_uses_logical_slots_and_export_marks_out_of_frame():
    assigned = assign_tactical_roster(raw_roster(count=4), calibrated=True)
    summary = build_player_summary(assigned, fps=25.0, calibrated=True)
    assert summary.groupby("team")["slot_number"].nunique().max() <= 11
    exported = build_position_export(assigned)
    players = exported[exported["role"].eq("Jugador")]
    assert set(players["status"]).issuperset({"visible", "out_of_frame"})
    assert players.groupby(["frame", "team"]).size().eq(11).all()
    outside = players[players["status"].eq("out_of_frame")]
    assert outside["x_m"].isna().all() and outside["y_m"].isna().all()


def test_initial_roles_follow_attack_direction():
    assigned = assign_tactical_roster(raw_roster(count=11), calibrated=True)
    first = assigned[assigned["frame"].eq(0)]
    blue = first[first["team"].eq("Azul")].groupby("tactical_role")["x_m"].mean()
    red = first[first["team"].eq("Rojo")].groupby("tactical_role")["x_m"].mean()
    assert blue["Defensa"] < blue["Delantero"]
    assert red["Defensa"] > red["Delantero"]


def test_shirt_colour_feature_keeps_white_and_separates_green():
    white = np.full((100, 60, 3), (245, 245, 245), dtype=np.uint8)
    green = np.full((100, 60, 3), (35, 150, 45), dtype=np.uint8)
    box = np.asarray([0, 0, 60, 100], dtype=float)
    white_feature = _extract_color_feature(white, box)
    green_feature = _extract_color_feature(green, box)
    assert white_feature is not None
    assert green_feature is not None
    assert np.linalg.norm(white_feature - green_feature) > 0.5


def test_manual_kit_colours_assign_white_and_green_consistently():
    assigner = TeamAssigner(blue_reference="#F5F5F5", red_reference="#23962D")
    white = np.full((100, 60, 3), (245, 245, 245), dtype=np.uint8)
    green = np.full((100, 60, 3), (45, 150, 35), dtype=np.uint8)
    box = np.asarray([0, 0, 60, 100], dtype=float)
    assigner.update(10, white, box)
    assigner.update(20, green, box)
    assigner.finalize()
    assert assigner.label(10) == "Azul"
    assert assigner.label(20) == "Rojo"


def test_detected_goalkeepers_use_nearest_defended_goal():
    rows = pd.DataFrame([
        {"time_s": 0.0, "x_m": 3.0, "detected_goalkeeper": True, "team": "Sin asignar"},
        {"time_s": 0.0, "x_m": 101.0, "detected_goalkeeper": True, "team": "Sin asignar"},
    ])
    assigned = _assign_detected_goalkeepers(
        rows,
        attack_blue="+x",
        attack_red="-x",
        halftime_s=None,
        switch_ends_at_halftime=False,
    )
    assert list(assigned["team"]) == ["Azul", "Rojo"]
    assert assigned["goalkeeper_candidate"].all()
