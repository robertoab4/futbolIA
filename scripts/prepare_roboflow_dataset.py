"""Extract and normalize a Roboflow YOLO dataset for club training."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import zipfile

import yaml


CANONICAL_CLASSES = [
    "assistant_referee",
    "ball",
    "goalkeeper",
    "player",
    "referee",
]
CLASS_ALIASES = {
    "goolkeaper": "goalkeeper",
    "goal keeper": "goalkeeper",
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def safe_extract(zip_path: Path, output_dir: Path) -> None:
    """Extract a ZIP while rejecting traversal and absolute paths."""

    output_dir.mkdir(parents=True, exist_ok=False)
    root = output_dir.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for entry in archive.infolist():
            relative = PurePosixPath(entry.filename)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Ruta insegura dentro del ZIP: {entry.filename}")
            target = output_dir.joinpath(*relative.parts)
            if not target.resolve().is_relative_to(root):
                raise ValueError(f"Ruta fuera del destino: {entry.filename}")
            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as source, target.open("wb") as destination:
                shutil.copyfileobj(source, destination)


def load_class_names(data_yaml: Path) -> tuple[dict[str, object], list[str]]:
    payload = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("names"), list):
        raise ValueError(f"data.yaml no contiene una lista de clases: {data_yaml}")
    return payload, [str(value).strip().lower() for value in payload["names"]]


def class_remap(class_names: list[str]) -> dict[int, int]:
    mapping: dict[int, int] = {}
    for old_id, raw_name in enumerate(class_names):
        name = CLASS_ALIASES.get(raw_name, raw_name)
        if name not in CANONICAL_CLASSES:
            raise ValueError(f"Clase no reconocida: {raw_name}")
        mapping[old_id] = CANONICAL_CLASSES.index(name)
    return mapping


def remap_labels(output_dir: Path, mapping: dict[int, int]) -> tuple[int, int]:
    files = 0
    boxes = 0
    for label_path in sorted(output_dir.glob("*/labels/*.txt")):
        normalized: list[str] = []
        for line_number, raw_line in enumerate(
            label_path.read_text(encoding="utf-8").splitlines(),
            start=1,
        ):
            parts = raw_line.split()
            if not parts:
                continue
            if len(parts) != 5:
                raise ValueError(f"Etiqueta inválida {label_path}:{line_number}")
            old_id = int(parts[0])
            if old_id not in mapping:
                raise ValueError(f"Clase fuera de rango {label_path}:{line_number}")
            coordinates = [float(value) for value in parts[1:]]
            if any(value < 0.0 or value > 1.0 for value in coordinates):
                raise ValueError(f"Coordenada YOLO fuera de 0–1 {label_path}:{line_number}")
            normalized.append(" ".join([str(mapping[old_id]), *parts[1:]]))
            boxes += 1
        label_path.write_text(
            "\n".join(normalized) + ("\n" if normalized else ""),
            encoding="utf-8",
        )
        files += 1
    return files, boxes


def image_hashes(dataset_dir: Path) -> set[str]:
    hashes: set[str] = set()
    for path in dataset_dir.glob("*/images/*"):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            hashes.add(hashlib.sha256(path.read_bytes()).hexdigest())
    return hashes


def image_file_count(dataset_dir: Path) -> int:
    return sum(
        1
        for path in dataset_dir.glob("*/images/*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def duplicate_box_pairs(dataset_dir: Path, threshold: float = 0.95) -> int:
    """Count highly overlapping same-class annotations after remapping."""

    duplicates = 0
    for path in dataset_dir.glob("*/labels/*.txt"):
        boxes: list[tuple[int, float, float, float, float]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            values = line.split()
            if len(values) == 5:
                boxes.append((int(values[0]), *(float(value) for value in values[1:])))
        for index, first in enumerate(boxes):
            for second in boxes[index + 1:]:
                if first[0] != second[0]:
                    continue
                _, x1, y1, w1, h1 = first
                _, x2, y2, w2, h2 = second
                left = max(x1 - w1 / 2, x2 - w2 / 2)
                right = min(x1 + w1 / 2, x2 + w2 / 2)
                top = max(y1 - h1 / 2, y2 - h2 / 2)
                bottom = min(y1 + h1 / 2, y2 + h2 / 2)
                intersection = max(0.0, right - left) * max(0.0, bottom - top)
                union = w1 * h1 + w2 * h2 - intersection
                if union > 0 and intersection / union >= threshold:
                    duplicates += 1
    return duplicates


def normalize_yaml(
    data_yaml: Path,
    payload: dict[str, object],
) -> None:
    normalized = {
        "train": "../train/images",
        "val": "../valid/images",
        "test": "../test/images",
        "nc": len(CANONICAL_CLASSES),
        "names": CANONICAL_CLASSES,
    }
    if isinstance(payload.get("roboflow"), dict):
        normalized["roboflow"] = payload["roboflow"]
    data_yaml.write_text(
        yaml.safe_dump(normalized, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Descomprime y normaliza un ZIP YOLO exportado por Roboflow."
    )
    parser.add_argument("zip_path", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--previous", type=Path, default=None)
    args = parser.parse_args()

    zip_path = args.zip_path.expanduser().resolve()
    output = args.output.expanduser().resolve()
    previous = args.previous.expanduser().resolve() if args.previous else None
    if not zip_path.is_file():
        raise FileNotFoundError(zip_path)
    if output.exists():
        raise FileExistsError(f"El destino ya existe: {output}")

    safe_extract(zip_path, output)
    data_yaml = output / "data.yaml"
    payload, original_names = load_class_names(data_yaml)
    mapping = class_remap(original_names)
    label_files, boxes = remap_labels(output, mapping)
    normalize_yaml(data_yaml, payload)

    current_hashes = image_hashes(output)
    current_image_files = image_file_count(output)
    previous_hashes = image_hashes(previous) if previous and previous.is_dir() else set()
    report = {
        "zip": str(zip_path),
        "output": str(output),
        "original_classes": original_names,
        "canonical_classes": CANONICAL_CLASSES,
        "class_mapping": {str(key): value for key, value in mapping.items()},
        "image_files": current_image_files,
        "unique_images": len(current_hashes),
        "duplicate_image_files": current_image_files - len(current_hashes),
        "new_images_vs_previous": len(current_hashes - previous_hashes),
        "reused_images_vs_previous": len(current_hashes & previous_hashes),
        "label_files": label_files,
        "boxes": boxes,
        "duplicate_box_pairs_iou_0_95": duplicate_box_pairs(output),
    }
    (output / "normalization_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
