import numpy as np
import pandas as pd
import pytest

from football_analytics.assignments import assign_tactical_roster
from football_analytics.team_classifier import (
    KIT_FEATURE_COLUMNS,
    TeamAssigner,
    _extract_color_feature,
    reclassify_teams_from_anchors,
    restore_automatic_team_assignments,
)


BOX = np.asarray([0, 0, 60, 100], dtype=float)


def shirt_frame(bgr: tuple[int, int, int], shadow: int = 0) -> np.ndarray:
    frame = np.full((100, 60, 3), bgr, dtype=np.uint8)
    if shadow:
        frame[:, :30] = np.clip(frame[:, :30].astype(int) - shadow, 0, 255).astype(np.uint8)
    return frame


def test_real_kit_clusters_are_learned_before_reference_mapping():
    assigner = TeamAssigner(
        blue_reference="#F4F4F4",
        red_reference="#23962D",
        minimum_confidence=0.12,
    )
    for _ in range(8):
        assigner.update(10, shirt_frame((242, 242, 242), shadow=35), BOX, 0.92)
        assigner.update(11, shirt_frame((225, 225, 225)), BOX, 0.90)
        assigner.update(20, shirt_frame((35, 145, 45), shadow=22), BOX, 0.94)
        assigner.update(21, shirt_frame((45, 165, 55)), BOX, 0.91)
    assigner.finalize()
    assert assigner.label(10) == assigner.label(11) == "Azul"
    assert assigner.label(20) == assigner.label(21) == "Rojo"
    assert min(assigner.assignment(track).confidence for track in (10, 11, 20, 21)) >= 0.12


def test_identity_swap_becomes_ambiguous_instead_of_wrong_team():
    assigner = TeamAssigner(
        blue_reference="#F4F4F4",
        red_reference="#23962D",
        minimum_confidence=0.15,
    )
    white = shirt_frame((240, 240, 240))
    green = shirt_frame((35, 150, 45))
    for _ in range(8):
        assigner.update(1, white, BOX, 0.95)
        assigner.update(2, green, BOX, 0.95)
        assigner.update(99, white, BOX, 0.95)
        assigner.update(99, green, BOX, 0.95)
    assigner.finalize()
    assert assigner.label(1) == "Azul"
    assert assigner.label(2) == "Rojo"
    assert assigner.label(99) == "Sin asignar"


def cached_colour_rows() -> pd.DataFrame:
    white = _extract_color_feature(shirt_frame((242, 242, 242)), BOX)
    green = _extract_color_feature(shirt_frame((35, 150, 45)), BOX)
    rows = []
    for frame in range(4):
        for track_id, feature in ((1, white), (2, white), (11, green), (12, green)):
            row = {
                "frame": frame,
                "time_s": frame / 25.0,
                "track_id": track_id,
                "internal_id": track_id,
                "role": "Jugador",
                "team": "Sin asignar",
                "detected_team": "Sin asignar",
                "team_confidence": 0.0,
                "team_samples": 4,
                "team_source": "prueba",
                "kit_quality": 0.9,
                "x_m": float(track_id),
                "y_m": 20.0,
                "confidence": 0.9,
                "grass_score": 0.9,
            }
            row.update(dict(zip(KIT_FEATURE_COLUMNS, feature)))
            rows.append(row)
    return pd.DataFrame(rows)


def test_coach_anchors_reclassify_cached_tracks_and_can_be_removed():
    source = cached_colour_rows()
    classified = reclassify_teams_from_anchors(source, [1], [11], minimum_confidence=0.10)
    assert set(classified.loc[classified["track_id"].isin([1, 2]), "team"]) == {"Azul"}
    assert set(classified.loc[classified["track_id"].isin([11, 12]), "team"]) == {"Rojo"}
    assert set(classified.loc[classified["track_id"].eq(1), "team_confidence"]) == {1.0}
    restored = restore_automatic_team_assignments(classified)
    assert set(restored["team"]) == {"Sin asignar"}


def test_old_cache_without_kit_samples_requests_one_reanalysis():
    old = cached_colour_rows().drop(columns=list(KIT_FEATURE_COLUMNS))
    with pytest.raises(ValueError, match="Reanaliza el vídeo"):
        reclassify_teams_from_anchors(old, [1], [11])


def test_ambiguous_players_remain_visible_but_outside_both_rosters():
    source = cached_colour_rows()
    source.loc[source["track_id"].isin([1, 2]), "team"] = "Azul"
    source.loc[source["track_id"].eq(11), "team"] = "Rojo"
    assigned = assign_tactical_roster(source, calibrated=False)
    ambiguous = assigned[assigned["track_id"].eq(12)]
    assert not ambiguous.empty
    assert set(ambiguous["team"]) == {"Sin asignar"}
    assert ambiguous["slot_number"].isna().all()
    assert assigned[assigned["team"].isin(["Azul", "Rojo"])].groupby(["frame", "team"]).size().max() <= 11
