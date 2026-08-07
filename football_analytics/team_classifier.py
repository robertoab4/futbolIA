"""Robust, explainable classification of football kits into two teams.

The detector only locates people.  Team membership is inferred afterwards
from the upper-torso pixels and must remain independent from Roboflow classes:
kit colours change from match to match.  The implementation learns the two
colours actually present in the video; approximate UI colours anchor and name
those learned clusters as ``Azul`` or ``Rojo``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd


KIT_FEATURE_COLUMNS = (
    "kit_red",
    "kit_green",
    "kit_blue",
    "kit_hue_cos",
    "kit_hue_sin",
    "kit_saturation",
    "kit_value",
)

# Hue carries more information than illumination for green/blue/red shirts,
# while RGB and value keep white, grey and black kits distinguishable.
_FEATURE_WEIGHTS = np.asarray([0.85, 0.85, 0.85, 1.35, 1.35, 1.0, 0.55], dtype=np.float32)


@dataclass(frozen=True)
class KitObservation:
    feature: np.ndarray
    quality: float


@dataclass(frozen=True)
class TeamAssignment:
    team: str
    confidence: float
    samples: int
    source: str


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Column-wise weighted median, robust to numbers and shirt patterns."""

    if len(values) == 0:
        raise ValueError("No hay muestras para calcular la mediana de equipación.")
    safe_weights = np.maximum(np.asarray(weights, dtype=float), 1e-6)
    output = []
    for column in range(values.shape[1]):
        order = np.argsort(values[:, column])
        ordered = values[order, column]
        cumulative = np.cumsum(safe_weights[order])
        index = int(np.searchsorted(cumulative, cumulative[-1] * 0.5, side="left"))
        output.append(float(ordered[min(index, len(ordered) - 1)]))
    return np.asarray(output, dtype=np.float32)


def _feature_distance(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.linalg.norm((np.asarray(left) - np.asarray(right)) * _FEATURE_WEIGHTS))


def _extract_color_observation(
    frame: np.ndarray,
    box: np.ndarray,
    detection_confidence: float = 1.0,
) -> KitObservation | None:
    """Extract colour evidence from the central upper torso.

    The crop deliberately avoids the head, arms, shorts and most pitch pixels.
    Low-saturation pixels are retained because they are essential for white
    kits.  Very dark pixels are ignored because they are usually shadows,
    numbers or compression artefacts.
    """

    import cv2

    x1, y1, x2, y2 = [int(round(float(value))) for value in box]
    height, width = frame.shape[:2]
    x1, x2 = max(0, x1), min(width, x2)
    y1, y2 = max(0, y1), min(height, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    box_height = y2 - y1
    box_width = x2 - x1
    shirt = frame[
        y1 + int(box_height * 0.14): y1 + int(box_height * 0.54),
        x1 + int(box_width * 0.18): x1 + int(box_width * 0.82),
    ]
    if shirt.size == 0:
        return None
    pixels_bgr = shirt.reshape(-1, 3).astype(np.float32)
    hsv = cv2.cvtColor(shirt, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    visible = hsv[:, 2] > 28
    if int(visible.sum()) < 8:
        return None
    selected_hsv = hsv[visible]
    selected_rgb = pixels_bgr[visible][:, ::-1] / 255.0
    rgb = np.median(selected_rgb, axis=0)
    saturation = float(np.median(selected_hsv[:, 1]) / 255.0)
    value = float(np.median(selected_hsv[:, 2]) / 255.0)
    colourful = selected_hsv[:, 1] > 35
    if int(colourful.sum()) >= 8:
        hue = selected_hsv[colourful, 0] / 180.0 * 2.0 * math.pi
        hue_cos = float(np.average(np.cos(hue), weights=selected_hsv[colourful, 1])) * saturation
        hue_sin = float(np.average(np.sin(hue), weights=selected_hsv[colourful, 1])) * saturation
    else:
        hue_cos = 0.0
        hue_sin = 0.0
    feature = np.asarray(
        [float(rgb[0]), float(rgb[1]), float(rgb[2]), hue_cos, hue_sin, saturation, value],
        dtype=np.float32,
    )
    spread = float(np.median(np.linalg.norm(selected_rgb - rgb[None, :], axis=1)))
    uniformity = float(np.clip(1.0 - spread * 1.8, 0.20, 1.0))
    size_quality = float(np.clip(box_height / 42.0, 0.20, 1.0))
    pixel_quality = float(np.clip(math.sqrt(int(visible.sum())) / 18.0, 0.25, 1.0))
    quality = float(np.clip(detection_confidence, 0.05, 1.0) * uniformity * size_quality * pixel_quality)
    return KitObservation(feature=feature, quality=max(quality, 0.03))


def _extract_color_feature(frame: np.ndarray, box: np.ndarray) -> np.ndarray | None:
    """Compatibility helper used by diagnostics and existing callers."""

    observation = _extract_color_observation(frame, box)
    return observation.feature if observation is not None else None


def _feature_from_hex(colour: str | None) -> np.ndarray | None:
    """Represent an approximate UI shirt colour in the same feature space."""

    if not colour:
        return None
    value = str(colour).strip().lstrip("#")
    if len(value) != 6:
        return None
    try:
        red, green, blue = (int(value[index:index + 2], 16) for index in (0, 2, 4))
    except ValueError:
        return None
    sample = np.full((32, 32, 3), (blue, green, red), dtype=np.uint8)
    return _extract_color_feature(sample, np.asarray([0, 0, 32, 32], dtype=float))


def _run_two_means(
    data: np.ndarray,
    weights: np.ndarray,
    initial: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    scaled = data * _FEATURE_WEIGHTS[None, :]
    centers = initial * _FEATURE_WEIGHTS[None, :]
    labels = np.zeros(len(data), dtype=int)
    for _ in range(30):
        distances = ((scaled[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = np.argmin(distances, axis=1)
        if len(np.unique(labels)) != 2:
            return None
        updated = []
        for cluster in range(2):
            indexes = np.flatnonzero(labels == cluster)
            cluster_distances = distances[indexes, cluster]
            if len(indexes) >= 8:
                threshold = float(np.quantile(cluster_distances, 0.90))
                indexes = indexes[cluster_distances <= threshold]
            cluster_weights = weights[indexes]
            updated.append(np.average(scaled[indexes], axis=0, weights=cluster_weights))
        updated_centers = np.asarray(updated, dtype=np.float32)
        if np.allclose(updated_centers, centers, atol=1e-5):
            centers = updated_centers
            break
        centers = updated_centers
    distances = ((scaled[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    labels = np.argmin(distances, axis=1)
    cluster_weights = np.asarray([weights[labels == index].sum() for index in range(2)], dtype=float)
    if np.any(cluster_weights <= 0):
        return None
    imbalance = float(cluster_weights.min() / cluster_weights.sum())
    score = float(np.sum(weights * distances[np.arange(len(data)), labels]) / weights.sum())
    if imbalance < 0.16:
        score += float((0.16 - imbalance) * 4.0)
    return centers / _FEATURE_WEIGHTS[None, :], labels, score


def _fit_reference_guided_centers(
    profiles: np.ndarray,
    weights: np.ndarray,
    references: np.ndarray,
) -> np.ndarray | None:
    """Adapt approximate picker colours to broadcast lighting without swapping kits.

    A free k-means objective can split the most fragmented/dominant team into
    bright and shadow clusters.  Starting from the coach's two approximate
    colours and retaining a small semantic pull prevents that failure while
    still learning the real pixels present in this particular match.
    """

    reference_distances = np.asarray([
        [_feature_distance(profile, reference) for reference in references]
        for profile in profiles
    ], dtype=float)
    labels = np.argmin(reference_distances, axis=1)
    if len(np.unique(labels)) != 2:
        return None
    centers = references.copy().astype(np.float32)
    for _ in range(12):
        updated: list[np.ndarray] = []
        for cluster in range(2):
            mask = labels == cluster
            if not mask.any():
                return None
            updated.append(_weighted_median(profiles[mask], weights[mask]))
        centers = np.asarray(updated, dtype=np.float32)
        learned_distances = np.asarray([
            [_feature_distance(profile, center) for center in centers]
            for profile in profiles
        ], dtype=float)
        # The learned centre handles shadows/camera colour; the reference term
        # keeps a dominant team from being split into two illumination groups.
        scale = np.maximum(np.median(learned_distances, axis=0), 0.08)
        reference_scale = np.maximum(np.median(reference_distances, axis=0), 0.08)
        combined = learned_distances / scale[None, :] + 0.32 * reference_distances / reference_scale[None, :]
        new_labels = np.argmin(combined, axis=1)
        if len(np.unique(new_labels)) != 2:
            break
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
    return centers


def _fit_two_kit_centers(
    profiles: np.ndarray,
    weights: np.ndarray,
    references: np.ndarray | None,
) -> np.ndarray | None:
    if len(profiles) < 2:
        return references.copy() if references is not None and len(references) == 2 else None
    if references is not None and len(references) == 2:
        guided = _fit_reference_guided_centers(profiles, weights, references)
        if guided is not None:
            return guided
    scaled = profiles * _FEATURE_WEIGHTS[None, :]
    centre = np.average(scaled, axis=0, weights=weights)
    _, _, axes = np.linalg.svd((scaled - centre[None, :]) * np.sqrt(weights[:, None]), full_matrices=False)
    projection = (scaled - centre[None, :]) @ axes[0]
    lower = projection <= np.median(projection)
    if lower.all() or (~lower).all():
        lower[np.argmin(projection)] = True
        lower[np.argmax(projection)] = False
    seeds: list[np.ndarray] = [
        np.asarray([
            np.average(profiles[lower], axis=0, weights=weights[lower]),
            np.average(profiles[~lower], axis=0, weights=weights[~lower]),
        ], dtype=np.float32)
    ]
    pairwise = ((scaled[:, None, :] - scaled[None, :, :]) ** 2).sum(axis=2)
    persistence = np.sqrt(weights[:, None] * weights[None, :])
    first, second = np.unravel_index(int(np.argmax(pairwise * persistence)), pairwise.shape)
    if first != second:
        seeds.append(np.asarray([profiles[first], profiles[second]], dtype=np.float32))
    if references is not None and len(references) == 2:
        distances = np.asarray([
            [_feature_distance(profile, reference) for profile in profiles]
            for reference in references
        ])
        first = int(np.argmin(distances[0]))
        order = np.argsort(distances[1])
        second = int(next((value for value in order if int(value) != first), order[0]))
        seeds.append(np.asarray([profiles[first], profiles[second]], dtype=np.float32))
    candidates = [result for seed in seeds if (result := _run_two_means(profiles, weights, seed)) is not None]
    if not candidates:
        return None
    centers, _labels, _score = min(candidates, key=lambda result: result[2])
    return centers.astype(np.float32)


def _assignment_from_observations(
    values: np.ndarray,
    qualities: np.ndarray,
    centers: np.ndarray,
    minimum_confidence: float,
    source: str,
) -> TeamAssignment:
    if len(values) == 0 or centers is None or len(centers) < 2:
        return TeamAssignment("Sin asignar", 0.0, 0, source)
    scaled_values = values * _FEATURE_WEIGHTS[None, :]
    scaled_centers = centers * _FEATURE_WEIGHTS[None, :]
    distances = np.sqrt(((scaled_values[:, None, :] - scaled_centers[None, :, :]) ** 2).sum(axis=2))
    labels = np.argmin(distances, axis=1)
    margins = np.abs(distances[:, 1] - distances[:, 0]) / np.maximum(distances.sum(axis=1), 1e-6)
    votes = np.asarray([
        np.sum(qualities[labels == index] * (0.20 + 0.80 * margins[labels == index]))
        for index in range(2)
    ])
    plain_votes = np.asarray([
        np.sum(qualities[labels == index])
        for index in range(2)
    ])
    winner = int(np.argmax(votes))
    vote_share = float(votes[winner] / max(votes.sum(), 1e-6))
    plain_share = float(plain_votes[winner] / max(plain_votes.sum(), 1e-6))
    # A tracker identity containing substantial evidence from both shirts is
    # most likely an ID swap.  Large colour margins must not hide that split.
    agreement_share = min(vote_share, plain_share)
    consistency = float(np.clip((agreement_share - 0.5) * 2.0, 0.0, 1.0))
    margin = float(np.median(margins[labels == winner])) if np.any(labels == winner) else 0.0
    sample_factor = float(np.clip(0.58 + 0.13 * math.log2(len(values) + 1), 0.58, 1.0))
    confidence = float(np.clip((consistency * 0.65 + margin * 0.35) * sample_factor, 0.0, 1.0))
    team = "Azul" if winner == 0 else "Rojo"
    if vote_share < 0.58 or plain_share < 0.58 or confidence < float(minimum_confidence):
        team = "Sin asignar"
    return TeamAssignment(team, confidence, int(len(values)), source)


class TeamAssigner:
    """Learn two real kit clusters and aggregate evidence over each track."""

    def __init__(
        self,
        max_features_per_track: int = 40,
        blue_reference: str | None = None,
        red_reference: str | None = None,
        minimum_confidence: float = 0.18,
    ):
        self.features: dict[int, list[np.ndarray]] = {}
        self.qualities: dict[int, list[float]] = {}
        self.seen: dict[int, int] = {}
        self.max_features_per_track = max(4, int(max_features_per_track))
        self.minimum_confidence = float(np.clip(minimum_confidence, 0.0, 1.0))
        blue = _feature_from_hex(blue_reference)
        red = _feature_from_hex(red_reference)
        self.reference_centers = np.asarray([blue, red], dtype=np.float32) if blue is not None and red is not None else None
        self.centers: np.ndarray | None = None
        self.assignments: dict[int, TeamAssignment] = {}

    def update(
        self,
        track_id: int,
        frame: np.ndarray,
        box: np.ndarray,
        detection_confidence: float = 1.0,
    ) -> KitObservation | None:
        observation = _extract_color_observation(frame, box, detection_confidence)
        if observation is None:
            return None
        key = int(track_id)
        values = self.features.setdefault(key, [])
        qualities = self.qualities.setdefault(key, [])
        seen = self.seen.get(key, 0)
        self.seen[key] = seen + 1
        if len(values) < self.max_features_per_track:
            values.append(observation.feature)
            qualities.append(observation.quality)
        elif observation.quality >= 0.08:
            # Deterministic reservoir replacement keeps evidence from the
            # whole clip, so a tracker identity swap is exposed as ambiguity.
            index = seen % self.max_features_per_track
            values[index] = observation.feature
            qualities[index] = observation.quality
        return observation

    def finalize(self) -> None:
        profiles: list[np.ndarray] = []
        profile_weights: list[float] = []
        eligible = [track for track, values in self.features.items() if len(values) >= 3]
        if len(eligible) < 4:
            eligible = [track for track, values in self.features.items() if values]
        for track_id in sorted(eligible):
            values = np.asarray(self.features[track_id], dtype=np.float32)
            qualities = np.asarray(self.qualities[track_id], dtype=float)
            profiles.append(_weighted_median(values, qualities))
            profile_weights.append(float(np.clip(math.sqrt(len(values)) * np.mean(qualities), 0.15, 5.0)))
        if len(profiles) < 2:
            self.centers = self.reference_centers.copy() if self.reference_centers is not None else None
        else:
            data = np.asarray(profiles, dtype=np.float32)
            weights = np.asarray(profile_weights, dtype=float)
            learned = _fit_two_kit_centers(data, weights, self.reference_centers)
            if learned is None:
                self.centers = self.reference_centers.copy() if self.reference_centers is not None else None
            elif self.reference_centers is None:
                self.centers = learned
            else:
                direct = _feature_distance(learned[0], self.reference_centers[0]) + _feature_distance(learned[1], self.reference_centers[1])
                swapped = _feature_distance(learned[1], self.reference_centers[0]) + _feature_distance(learned[0], self.reference_centers[1])
                self.centers = learned if direct <= swapped else learned[[1, 0]]
        source = "colores reales + referencias" if self.reference_centers is not None else "agrupación de equipaciones"
        self.assignments = {}
        for track_id, values in self.features.items():
            self.assignments[int(track_id)] = _assignment_from_observations(
                np.asarray(values, dtype=np.float32),
                np.asarray(self.qualities[track_id], dtype=float),
                self.centers,
                self.minimum_confidence,
                source,
            )

    def assignment(self, track_id: int) -> TeamAssignment:
        return self.assignments.get(int(track_id), TeamAssignment("Sin asignar", 0.0, 0, "sin muestra de camiseta"))

    def label(self, track_id: int) -> str:
        return self.assignment(track_id).team


def reclassify_teams_from_anchors(
    tracks: pd.DataFrame,
    blue_anchor_ids: list[int],
    red_anchor_ids: list[int],
    minimum_confidence: float = 0.18,
) -> pd.DataFrame:
    """Reclassify cached rows from coach-selected kit examples, without YOLO."""

    if tracks.empty or not blue_anchor_ids or not red_anchor_ids:
        return tracks.copy()
    if not set(KIT_FEATURE_COLUMNS).issubset(tracks.columns):
        raise ValueError(
            "Este análisis no contiene muestras de equipación. Reanaliza el vídeo una vez con la versión actual."
        )
    if set(map(int, blue_anchor_ids)) & set(map(int, red_anchor_ids)):
        raise ValueError("Un jugador no puede ser muestra de las dos equipaciones.")
    output = tracks.copy()
    identity = "internal_id" if "internal_id" in output else "track_id"
    players = output[output.get("role", pd.Series("Jugador", index=output.index)).eq("Jugador")].copy()
    numeric_features = players[list(KIT_FEATURE_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    complete = numeric_features.notna().all(axis=1)
    players = players.loc[complete].copy()
    numeric_features = numeric_features.loc[complete]
    if players.empty:
        raise ValueError("No hay muestras de camiseta válidas para recalibrar los equipos.")
    qualities = pd.to_numeric(players.get("kit_quality", 1.0), errors="coerce").fillna(0.2).clip(0.03, 1.0)

    def prototype(anchor_ids: list[int]) -> np.ndarray:
        mask = pd.to_numeric(players[identity], errors="coerce").isin([int(value) for value in anchor_ids])
        if not mask.any():
            raise ValueError("Una muestra de equipación no existe en los tracks analizados.")
        return _weighted_median(numeric_features.loc[mask].to_numpy(np.float32), qualities.loc[mask].to_numpy(float))

    centers = np.asarray([prototype(blue_anchor_ids), prototype(red_anchor_ids)], dtype=np.float32)
    if _feature_distance(centers[0], centers[1]) < 0.12:
        raise ValueError("Las dos muestras de equipación son demasiado parecidas; selecciona jugadores más visibles.")
    if "automatic_team_original" not in output:
        output["automatic_team_original"] = output.get("detected_team", output.get("team", "Sin asignar"))
        output["automatic_team_confidence_original"] = output.get("team_confidence", 0.0)
        output["automatic_team_samples_original"] = output.get("team_samples", 0)
        output["automatic_team_source_original"] = output.get("team_source", "clasificación automática")
    for track_id, group in players.groupby("track_id"):
        indexes = group.index
        values = numeric_features.loc[indexes].to_numpy(np.float32)
        group_quality = qualities.loc[indexes].to_numpy(float)
        assignment = _assignment_from_observations(
            values,
            group_quality,
            centers,
            float(minimum_confidence),
            "muestras elegidas por el entrenador",
        )
        mask = output["track_id"].astype(int).eq(int(track_id)) & output.get("role", pd.Series("Jugador", index=output.index)).eq("Jugador")
        output.loc[mask, "team"] = assignment.team
        output.loc[mask, "detected_team"] = assignment.team
        output.loc[mask, "team_confidence"] = assignment.confidence
        output.loc[mask, "team_samples"] = assignment.samples
        output.loc[mask, "team_source"] = assignment.source
    for team, anchors in (("Azul", blue_anchor_ids), ("Rojo", red_anchor_ids)):
        mask = pd.to_numeric(output[identity], errors="coerce").isin([int(value) for value in anchors])
        mask &= output.get("role", pd.Series("Jugador", index=output.index)).eq("Jugador")
        output.loc[mask, ["team", "detected_team", "team_source"]] = [team, team, "muestra bloqueada por entrenador"]
        output.loc[mask, "team_confidence"] = 1.0
    return output


def restore_automatic_team_assignments(tracks: pd.DataFrame) -> pd.DataFrame:
    """Remove a saved anchor calibration while preserving detector output."""

    output = tracks.copy()
    if "automatic_team_original" not in output:
        return output
    player_mask = output.get("role", pd.Series("Jugador", index=output.index)).eq("Jugador")
    output.loc[player_mask, "team"] = output.loc[player_mask, "automatic_team_original"]
    output.loc[player_mask, "detected_team"] = output.loc[player_mask, "automatic_team_original"]
    original_fields = {
        "team_confidence": "automatic_team_confidence_original",
        "team_samples": "automatic_team_samples_original",
        "team_source": "automatic_team_source_original",
    }
    for current, original in original_fields.items():
        if original in output:
            output.loc[player_mask, current] = output.loc[player_mask, original]
    return output
