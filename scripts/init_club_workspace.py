"""Create the standard five-team folder layout for Fútbol 2D."""

from __future__ import annotations

import json

from football_analytics.club import combined_training_directory, ensure_club_workspace, team_directory


def main() -> None:
    teams = ensure_club_workspace()
    payload = {
        "equipos": {
            team.name: {directory: str(team_directory(team.slug, directory).resolve()) for directory in ("videos", "frames", "datasets", "modelos", "analisis")}
            for team in teams
        },
        "entrenamiento_combinado": {
            directory: str(combined_training_directory(directory).resolve())
            for directory in ("frames", "dataset", "modelos", "runs", "exports", "manifests")
        },
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
