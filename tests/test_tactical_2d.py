import numpy as np
import pandas as pd
import pytest

from football_analytics.corrections import (
    CorrectionSet,
    DefensiveLineSelection,
    HeatmapSettings,
    IdentityCorrection,
    PlayerCorrection,
    TeamColourCalibration,
    apply_identity_corrections,
    apply_manual_assignments,
    load_corrections,
    save_corrections,
)
from football_analytics.defensive_line import (
    build_defensive_line_metrics,
    defensive_interval_summary,
    defensive_line_snapshot,
    defensive_snapshot_metrics,
)
from football_analytics.geometry import build_pitch_transform
from football_analytics.heatmaps import export_heatmap_png, heatmap_matrix, valid_heatmap_positions
from football_analytics.interactive_video import build_interactive_video_html
from football_analytics.trajectory import (
    TrajectoryConfig,
    attack_direction_at_time,
    foot_contact_from_box,
    stabilize_trajectories,
)


def player_tracks(frames=(0, 1, 2), identities=range(2, 7)) -> pd.DataFrame:
    rows = []
    for frame in frames:
        for offset, identity in enumerate(identities):
            rows.append({
                "frame": frame,
                "time_s": frame * 0.1,
                "track_id": identity,
                "internal_id": identity,
                "team": "Azul",
                "role": "Jugador",
                "slot_number": identity,
                "tactical_role": "Desconocido",
                "tactical_position": "Sin asignar",
                "x_m": 20.0 + frame * 0.4 + offset * 0.2,
                "y_m": 8.0 + offset * 10.0,
                "x_px": 100.0 + offset * 50.0,
                "y_px": 300.0,
                "x1_px": 90.0 + offset * 50.0,
                "y1_px": 200.0,
                "x2_px": 110.0 + offset * 50.0,
                "y2_px": 300.0,
                "confidence": 0.9,
                "coordinate_valid": True,
                "coordinate_outlier": False,
                "coordinate_confidence": 0.85,
                "status": "visible",
                "inferred": False,
            })
    return pd.DataFrame(rows)


def test_homography_rejects_coordinates_outside_pitch():
    transform = build_pitch_transform(100, 100, [[0, 0], [100, 0], [100, 100], [0, 100]])
    assert transform.project_validated(50, 50)[2]
    assert not transform.project_validated(150, 50)[2]


def test_feet_contact_uses_bottom_centre():
    assert foot_contact_from_box((10, 20, 30, 80)) == (20.0, 80.0)


def test_trajectory_smoothing_and_outlier_filtering():
    rows = pd.DataFrame([
        {"frame": 0, "time_s": 0.0, "track_id": 1, "internal_id": 1, "team": "Azul", "role": "Jugador", "x_m": 10.0, "y_m": 20.0, "confidence": 0.9},
        {"frame": 1, "time_s": 0.1, "track_id": 1, "internal_id": 1, "team": "Azul", "role": "Jugador", "x_m": 10.5, "y_m": 20.1, "confidence": 0.9},
        {"frame": 2, "time_s": 0.2, "track_id": 1, "internal_id": 1, "team": "Azul", "role": "Jugador", "x_m": 80.0, "y_m": 60.0, "confidence": 0.9},
        {"frame": 3, "time_s": 0.3, "track_id": 1, "internal_id": 1, "team": "Azul", "role": "Jugador", "x_m": 11.5, "y_m": 20.2, "confidence": 0.9},
    ])
    stable = stabilize_trajectories(rows, True, 0.9, TrajectoryConfig(smoothing_window=3))
    assert stable.loc[stable["frame"].eq(2), "coordinate_outlier"].iloc[0]
    assert stable.loc[stable["frame"].eq(2), "status"].iloc[0] == "invalid"
    assert stable.loc[stable["frame"].eq(3), "coordinate_valid"].iloc[0]


def test_manual_assignment_priority_and_goalkeeper_number():
    tracks = player_tracks()
    tracks["tactical_role"] = "Delantero"
    corrections = CorrectionSet(players=[
        PlayerCorrection(2, "Azul", 1, tactical_position="Portero", goalkeeper=True, locked=True),
        PlayerCorrection(3, "Azul", 4, tactical_position="Central derecho", locked=True),
    ])
    result = apply_manual_assignments(tracks, corrections)
    assert set(result.loc[result["internal_id"].eq(2), "slot_number"].astype(int)) == {1}
    assert set(result.loc[result["internal_id"].eq(2), "tactical_role"]) == {"Portero"}
    assert set(result.loc[result["internal_id"].eq(3), "tactical_role"]) == {"Defensa"}
    with pytest.raises(ValueError):
        PlayerCorrection(9, "Azul", 4, tactical_position="Portero").validate()


def test_manual_assignments_can_be_removed_and_keep_roster_constraints():
    tracks = player_tracks(identities=range(2, 14))
    tracks["team"] = "Rojo"
    tracks.loc[tracks["internal_id"].eq(2), "team"] = "Azul"
    corrected = apply_manual_assignments(
        tracks,
        CorrectionSet(players=[PlayerCorrection(3, "Azul", 2, tactical_position="Lateral derecho")]),
    )
    assert corrected.groupby(["frame", "team"]).size().max() <= 11
    assert not corrected.groupby(["frame", "team"])["slot_number"].apply(lambda values: values.duplicated().any()).any()
    restored = apply_manual_assignments(corrected, CorrectionSet())
    assert set(restored.loc[restored["track_id"].eq(3), "team"]) == {"Rojo"}
    assert set(restored.loc[restored["track_id"].eq(3), "tactical_position"]) == {"Sin asignar"}


def test_identity_correction_is_interval_aware():
    tracks = player_tracks(identities=[9])
    corrections = CorrectionSet(identity_corrections=[IdentityCorrection(9, 3, 1, 1)])
    result = apply_identity_corrections(tracks, corrections)
    assert list(result.sort_values("frame")["internal_id"]) == [9, 3, 9]


def test_corrections_persist_all_match_settings(tmp_path):
    path = tmp_path / "corrections.json"
    original = CorrectionSet(
        video_key="match",
        players=[PlayerCorrection(2, "Azul", 2, tactical_position="Lateral derecho", player_name="Alex", locked=True)],
        identity_corrections=[IdentityCorrection(22, 2, 100, 200)],
        defensive_lines=[DefensiveLineSelection("Azul", [2, 3, 4, 5])],
        attack_blue="-x",
        attack_red="+x",
        halftime_s=2700.0,
        switch_ends_at_halftime=True,
        pitch_length_m=100.0,
        pitch_width_m=64.0,
        team_colours=TeamColourCalibration([2], [4], 0.25),
        heatmap=HeatmapSettings(90, 58, 2.0, 0.6, 0.35, "samples", True),
    )
    save_corrections(path, original)
    loaded = load_corrections(path)
    assert loaded.players[0].tactical_position == "Lateral derecho"
    assert loaded.defensive_lines[0].track_ids == [2, 3, 4, 5]
    assert loaded.pitch_length_m == 100.0 and loaded.switch_ends_at_halftime
    assert loaded.team_colours.blue_anchor_ids == [2]
    assert loaded.team_colours.red_anchor_ids == [4]
    assert loaded.team_colours.minimum_confidence == 0.25
    assert loaded.heatmap.normalization == "samples"


@pytest.mark.parametrize("count", [3, 4, 5])
def test_manual_defensive_lines_support_three_four_and_five(count):
    tracks = player_tracks()
    ids = list(range(2, 2 + count))
    selection = DefensiveLineSelection("Azul", ids)
    snapshot = defensive_line_snapshot(tracks, selection, frame=1)
    assert list(snapshot["internal_id"].astype(int)) == ids
    assert list(snapshot["defensive_order"].astype(int)) == list(range(1, count + 1))


def test_temporary_defender_loss_is_estimated_then_removed():
    tracks = player_tracks(frames=(0, 2), identities=range(2, 6))
    selection = DefensiveLineSelection("Azul", [2, 3, 4, 5], max_estimation_frames=1)
    estimated = defensive_line_snapshot(tracks, selection, frame=1)
    assert len(estimated) == 4 and estimated["status"].eq("interpolated").all()
    expired = defensive_line_snapshot(tracks, selection, frame=4)
    assert expired.empty


def test_defensive_metrics_keep_manual_order_and_flag_large_gap():
    tracks = player_tracks(frames=(0, 1, 2), identities=range(2, 6))
    selection = DefensiveLineSelection("Azul", [5, 4, 3, 2], large_gap_m=5.0)
    snapshot = defensive_line_snapshot(tracks, selection, frame=1)
    metrics = defensive_snapshot_metrics(snapshot, selection, True)
    adjacent = metrics[metrics["metric"].str.contains("→")]
    assert len(adjacent) == 3
    assert adjacent["anomaly"].all()
    timeline = build_defensive_line_metrics(tracks, selection, True)
    summary = defensive_interval_summary(timeline)
    assert not summary.empty and {"mean_m", "min_m", "max_m"}.issubset(summary.columns)


def test_heatmap_filters_duplicates_outliers_and_normalizes(tmp_path):
    tracks = player_tracks(identities=[2])
    duplicate = tracks.iloc[[0]].copy()
    duplicate["confidence"] = 0.3
    outlier = tracks.iloc[[0]].copy()
    outlier["frame"] = 99
    outlier["time_s"] = 9.9
    outlier["coordinate_outlier"] = True
    source = pd.concat([tracks, duplicate, outlier], ignore_index=True)
    valid = valid_heatmap_positions(source, True, track_id=2, minimum_confidence=0.2)
    assert len(valid) == 3
    matrix = heatmap_matrix(valid, bins_x=12, bins_y=8, normalization="samples", smoothing_sigma=0)
    assert np.isclose(matrix.sum(), 1.0)
    target = export_heatmap_png(valid, tmp_path / "heat.png", settings=HeatmapSettings(24, 16, 1.0, 0.5, 0.2, "samples"))
    assert target.is_file() and target.stat().st_size > 0


def test_heatmap_halves_and_orientation_change():
    tracks = player_tracks(frames=(0, 1, 2), identities=[2])
    tracks["time_s"] = [10.0, 50.0, 60.0]
    tracks["x_m"] = [10.0, 20.0, 90.0]
    first = valid_heatmap_positions(tracks, True, half="first", halftime_s=45.0)
    second = valid_heatmap_positions(
        tracks,
        True,
        half="second",
        halftime_s=45.0,
        orient_to_attack=True,
        attack_blue="+x",
        switch_ends_at_halftime=True,
    )
    assert len(first) == 1 and len(second) == 2
    assert list(second["x_m"]) == [85.0, 15.0]
    assert attack_direction_at_time("+x", 44.9, 45.0, True) == "+x"
    assert attack_direction_at_time("+x", 45.0, 45.0, True) == "-x"


def test_interactive_player_contains_2d_controls_and_manual_line_only():
    tracks = player_tracks()
    line = DefensiveLineSelection("Azul", [2, 3, 4, 5])
    html = build_interactive_video_html(
        tracks,
        "/app/static/media/test.mp4",
        25.0,
        True,
        defensive_lines=[line],
    )
    for value in ("players", "goal_left", "goal_right", "touch_top", "touch_bottom", "point"):
        assert f'value="{value}"' in html
    assert 'id="timeline"' in html and 'id="map"' in html
    assert "defenseGroups()" in html
    assert 'value="def_mid"' not in html
