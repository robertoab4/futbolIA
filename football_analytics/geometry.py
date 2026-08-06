"""Pitch geometry helpers.

The fallback projection is intentionally called *normalized*, not metric. A
single broadcast camera cannot provide trustworthy metres without calibration.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0


@dataclass(frozen=True)
class PitchTransform:
    """Map image coordinates into a football pitch coordinate system."""

    image_width: int
    image_height: int
    pitch_length_m: float = PITCH_LENGTH_M
    pitch_width_m: float = PITCH_WIDTH_M
    matrix: np.ndarray | None = None
    calibrated: bool = False
    quality: float = 0.0

    def project(self, x_px: float, y_px: float) -> tuple[float, float]:
        if self.matrix is None:
            return (
                float(np.clip(x_px / max(self.image_width, 1), 0, 1) * self.pitch_length_m),
                float(np.clip(y_px / max(self.image_height, 1), 0, 1) * self.pitch_width_m),
            )

        point = np.array([x_px, y_px, 1.0], dtype=np.float64)
        projected_h = self.matrix @ point
        projected = projected_h[:2] / max(projected_h[2], 1e-12)
        return (
            # Do not clip calibrated coordinates: assistant referees and
            # coaches can legitimately be outside the pitch rectangle.
            float(projected[0]),
            float(projected[1]),
        )

    @property
    def metric_valid(self) -> bool:
        """Whether distances may be presented as estimated metres."""

        return bool(self.calibrated and self.matrix is not None and self.quality >= 0.55)

    def in_bounds(self, x_m: float, y_m: float, margin_m: float = 0.0) -> bool:
        return (
            -float(margin_m) <= float(x_m) <= self.pitch_length_m + float(margin_m)
            and -float(margin_m) <= float(y_m) <= self.pitch_width_m + float(margin_m)
        )

    def clamp(self, x_m: float, y_m: float) -> tuple[float, float]:
        return (
            float(np.clip(float(x_m), 0.0, self.pitch_length_m)),
            float(np.clip(float(y_m), 0.0, self.pitch_width_m)),
        )

    def project_validated(
        self,
        x_px: float,
        y_px: float,
        margin_m: float = 1.5,
    ) -> tuple[float, float, bool, float]:
        """Project, reject impossible coordinates and return confidence.

        The normalized fallback remains useful for a relative 2D view, but its
        metric confidence is always zero so callers cannot accidentally label
        it as metres.
        """

        x_m, y_m = self.project(x_px, y_px)
        if not np.isfinite([x_m, y_m]).all():
            return float("nan"), float("nan"), False, 0.0
        if not self.calibrated:
            return x_m, y_m, True, 0.0
        valid = self.in_bounds(x_m, y_m, margin_m=margin_m)
        if not valid:
            return x_m, y_m, False, 0.0
        clipped_x, clipped_y = self.clamp(x_m, y_m)
        edge_distance = min(
            clipped_x,
            self.pitch_length_m - clipped_x,
            clipped_y,
            self.pitch_width_m - clipped_y,
        )
        edge_factor = float(np.clip(0.75 + edge_distance / 20.0, 0.75, 1.0))
        return clipped_x, clipped_y, True, float(self.quality * edge_factor)


def _perspective_matrix(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Compute a homography from four or more point correspondences."""

    rows: list[list[float]] = []
    values: list[float] = []
    for (x, y), (u, v) in zip(source, target):
        rows.extend([
            [x, y, 1, 0, 0, 0, -u * x, -u * y],
            [0, 0, 0, x, y, 1, -v * x, -v * y],
        ])
        values.extend([u, v])
    matrix_a = np.asarray(rows, dtype=np.float64)
    vector_b = np.asarray(values, dtype=np.float64)
    if np.linalg.matrix_rank(matrix_a) < 8:
        raise ValueError("Los puntos de calibración son degenerados o están alineados.")
    solution, *_ = np.linalg.lstsq(matrix_a, vector_b, rcond=None)
    return np.asarray(
        [[solution[0], solution[1], solution[2]], [solution[3], solution[4], solution[5]], [solution[6], solution[7], 1.0]],
        dtype=np.float64,
    )


def parse_calibration(value: str | list[list[float]] | None) -> list[list[float]] | None:
    """Parse four image points in TL, TR, BR, BL order."""

    if value is None or value == "":
        return None
    if isinstance(value, str):
        try:
            points: Any = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError("La calibración debe ser JSON: [[x,y], [x,y], [x,y], [x,y]].") from exc
    else:
        points = value

    if not isinstance(points, list) or len(points) != 4:
        raise ValueError("La calibración necesita exactamente cuatro puntos.")
    parsed: list[list[float]] = []
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError("Cada punto de calibración debe tener formato [x, y].")
        parsed.append([float(point[0]), float(point[1])])
    return parsed


def parse_calibration_correspondences(
    value: str | list[list[float]] | dict[str, Any] | None,
    pitch_length_m: float = PITCH_LENGTH_M,
    pitch_width_m: float = PITCH_WIDTH_M,
) -> tuple[list[list[float]], list[list[float]]] | None:
    """Parse image/field correspondences or the legacy four-corner format."""

    if value is None or value == "":
        return None
    payload: Any = value
    if isinstance(value, str):
        try:
            payload = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError("La calibración debe ser JSON válido.") from exc
    if isinstance(payload, list):
        image_points = parse_calibration(payload)
        if image_points is None:
            return None
        field_points = [
            [0.0, 0.0],
            [float(pitch_length_m), 0.0],
            [float(pitch_length_m), float(pitch_width_m)],
            [0.0, float(pitch_width_m)],
        ]
        return image_points, field_points
    if not isinstance(payload, dict):
        raise ValueError("La calibración debe ser una lista de cuatro esquinas o un objeto con puntos de imagen y campo.")
    image = payload.get("image_points", payload.get("image"))
    field = payload.get("field_points", payload.get("field"))
    if not isinstance(image, list) or not isinstance(field, list) or len(image) != len(field) or len(image) < 4:
        raise ValueError("Se necesitan al menos cuatro correspondencias image_points/field_points con la misma longitud.")

    def parse_points(points: list[Any], label: str) -> list[list[float]]:
        parsed: list[list[float]] = []
        for point in points:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise ValueError(f"Cada punto de {label} debe tener formato [x, y].")
            parsed.append([float(point[0]), float(point[1])])
        return parsed

    return parse_points(image, "imagen"), parse_points(field, "campo")


def build_pitch_transform(
    image_width: int,
    image_height: int,
    image_points: str | list[list[float]] | dict[str, Any] | None = None,
    pitch_length_m: float = PITCH_LENGTH_M,
    pitch_width_m: float = PITCH_WIDTH_M,
) -> PitchTransform:
    """Create a normalized or calibrated image-to-pitch transform."""

    if float(pitch_length_m) <= 0 or float(pitch_width_m) <= 0:
        raise ValueError("Las dimensiones del terreno deben ser positivas.")
    correspondences = parse_calibration_correspondences(
        image_points,
        pitch_length_m=pitch_length_m,
        pitch_width_m=pitch_width_m,
    )
    if not correspondences:
        return PitchTransform(
            image_width=image_width,
            image_height=image_height,
            pitch_length_m=float(pitch_length_m),
            pitch_width_m=float(pitch_width_m),
        )
    image_values, field_values = correspondences
    src = np.asarray(image_values, dtype=np.float64)
    dst = np.asarray(field_values, dtype=np.float64)
    matrix = _perspective_matrix(src, dst)
    homogeneous = np.column_stack([src, np.ones(len(src))])
    projected_h = (matrix @ homogeneous.T).T
    projected = projected_h[:, :2] / projected_h[:, 2:3]
    if not np.isfinite(projected).all():
        raise ValueError("La homografía produce coordenadas no finitas.")
    rmse = float(np.sqrt(np.mean(np.sum((projected - dst) ** 2, axis=1))))
    image_coverage = float(
        np.clip(
            np.ptp(src[:, 0]) * np.ptp(src[:, 1])
            / max(float(image_width * image_height), 1.0),
            0.0,
            1.0,
        )
    )
    field_coverage = float(
        np.clip(
            np.ptp(dst[:, 0]) * np.ptp(dst[:, 1])
            / max(float(pitch_length_m * pitch_width_m), 1.0),
            0.0,
            1.0,
        )
    )
    reprojection_score = float(np.clip(1.0 - rmse / 3.0, 0.0, 1.0))
    # Four tightly grouped points can have zero reprojection error and still
    # extrapolate disastrously. Coverage therefore contributes to confidence.
    coverage_score = float(np.sqrt(image_coverage * field_coverage))
    quality = float(np.clip(reprojection_score * (0.55 + 0.45 * coverage_score), 0.0, 1.0))
    return PitchTransform(
        image_width=image_width,
        image_height=image_height,
        pitch_length_m=float(pitch_length_m),
        pitch_width_m=float(pitch_width_m),
        matrix=matrix,
        calibrated=True,
        quality=quality,
    )


def estimate_pitch_corners(frame: np.ndarray) -> tuple[list[list[float]] | None, float]:
    """Conservatively estimate a full-pitch green quadrilateral.

    The result is accepted only when a large, four-sided playing surface is
    visible. Broadcast crops that show only part of the pitch intentionally
    return no calibration instead of pretending that their image edges are the
    complete configured field boundary.
    """

    try:
        import cv2
    except ImportError:
        return None, 0.0
    if frame is None or frame.size == 0:
        return None, 0.0
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array((25, 30, 25), dtype=np.uint8), np.array((100, 255, 255), dtype=np.uint8))
    kernel = np.ones((11, 11), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, 0.0
    contour = max(contours, key=cv2.contourArea)
    area_ratio = float(cv2.contourArea(contour)) / max(float(width * height), 1.0)
    perimeter = cv2.arcLength(contour, True)
    polygon = cv2.approxPolyDP(cv2.convexHull(contour), 0.025 * perimeter, True)
    if len(polygon) != 4 or area_ratio < 0.45:
        return None, min(area_ratio, 0.49)
    points = polygon.reshape(4, 2).astype(float)
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    ordered = points[np.argsort(angles)]
    # Start at top-left, then enforce clockwise TL, TR, BR, BL.
    top = ordered[np.argsort(ordered[:, 1])[:2]]
    bottom = ordered[np.argsort(ordered[:, 1])[2:]]
    tl, tr = top[np.argsort(top[:, 0])]
    bl, br = bottom[np.argsort(bottom[:, 0])]
    edge_margin = min(
        tl[0], tr[1], width - tr[0], width - br[0],
        height - bl[1], height - br[1],
    )
    border_score = float(np.clip(1.0 - max(edge_margin, 0.0) / max(min(width, height) * 0.2, 1.0), 0.0, 1.0))
    quality = float(np.clip(area_ratio * 0.65 + border_score * 0.35, 0.0, 1.0))
    if quality < 0.70:
        return None, quality
    return [[float(x), float(y)] for x, y in (tl, tr, br, bl)], quality


def zone_name(
    x_m: float,
    y_m: float,
    pitch_length_m: float = PITCH_LENGTH_M,
    pitch_width_m: float = PITCH_WIDTH_M,
) -> str:
    """Return a coach-friendly 3x3 pitch zone label."""

    thirds = ("Defensivo", "Medio", "Ofensivo")
    lanes = ("Banda izquierda", "Carril central", "Banda derecha")
    third = max(0, min(int(x_m / (float(pitch_length_m) / 3)), 2))
    lane = max(0, min(int(y_m / (float(pitch_width_m) / 3)), 2))
    return f"{thirds[third]} · {lanes[lane]}"
