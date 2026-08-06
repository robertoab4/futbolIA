"""Collect per-team frames into the shared training folder.

Frames are copied, not moved, so the original category folders remain the
source of truth.  Annotation is still done in Roboflow after this collection.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import shutil

from football_analytics.club import TEAMS_ROOT, combined_training_directory, ensure_club_workspace


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def collect_frames() -> tuple[int, Path]:
    ensure_club_workspace()
    destination_root = combined_training_directory("frames")
    manifest_path = combined_training_directory("manifests") / "frames_combinados.csv"
    rows: list[dict[str, str]] = []
    copied = 0
    for team_root in sorted(path for path in TEAMS_ROOT.iterdir() if path.is_dir()):
        frame_root = team_root / "frames"
        if not frame_root.is_dir():
            continue
        for source in sorted(path for path in frame_root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES):
            relative = source.relative_to(frame_root)
            relative_stem = "__".join(relative.with_suffix("").parts)
            destination = destination_root / f"{team_root.name}__{relative_stem}{source.suffix.lower()}"
            shutil.copy2(source, destination)
            rows.append({
                "team": team_root.name,
                "source": str(source.resolve()),
                "destination": str(destination.resolve()),
            })
            copied += 1
    with manifest_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["team", "source", "destination"])
        writer.writeheader()
        writer.writerows(rows)
    return copied, manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Copia frames de cada categoría al dataset combinado.")
    parser.parse_args()
    copied, manifest_path = collect_frames()
    print(f"Frames copiados: {copied}")
    print(f"Manifiesto: {manifest_path.resolve()}")


if __name__ == "__main__":
    main()
