"""Club teams and the on-disk workspace used by the application.

The category of a video (Infantil, Cadete, ...) is deliberately separate from
the two tactical sides inside a match (Azul and Rojo).  This module owns the
former so that videos, datasets, models and analysis bundles do not get mixed
between club teams.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import unicodedata


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLUB_ROOT = PROJECT_ROOT / "club_data"
TEAMS_ROOT = CLUB_ROOT / "equipos"
TRAINING_ROOT = CLUB_ROOT / "entrenamiento"
COMBINED_TRAINING_ROOT = TRAINING_ROOT / "combinado"

TEAM_DIRECTORIES = ("videos", "frames", "datasets", "modelos", "analisis")
COMBINED_DIRECTORIES = ("frames", "dataset", "modelos", "runs", "exports", "manifests")


@dataclass(frozen=True)
class ClubTeam:
    """A club category used to organize a video analysis."""

    slug: str
    name: str
    fixed: bool = True


DEFAULT_CLUB_TEAMS = (
    ClubTeam("infantil", "Infantil"),
    ClubTeam("cadete", "Cadete"),
    ClubTeam("juvenil", "Juvenil"),
    ClubTeam("aficionado", "Aficionado"),
    ClubTeam("femenino", "Femenino"),
)
_DEFAULT_BY_SLUG = {team.slug: team for team in DEFAULT_CLUB_TEAMS}


def slugify_team(value: str) -> str:
    """Return a safe, stable folder name for a team/category."""

    normalized = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode("ascii")
    clean = re.sub(r"[^A-Za-z0-9]+", "_", normalized).strip("_").lower()
    if not clean:
        raise ValueError("El nombre del equipo no puede estar vacío.")
    return clean[:80]


def team_slug(value: str | ClubTeam) -> str:
    """Resolve either a label, slug or ``ClubTeam`` to its folder slug."""

    if isinstance(value, ClubTeam):
        return value.slug
    candidate = slugify_team(value)
    for team in DEFAULT_CLUB_TEAMS:
        if candidate in {team.slug, slugify_team(team.name)}:
            return team.slug
    return candidate


def team_name(value: str | ClubTeam) -> str:
    """Return the display name for a fixed or custom category."""

    slug = team_slug(value)
    if slug in _DEFAULT_BY_SLUG:
        return _DEFAULT_BY_SLUG[slug].name
    return slug.replace("_", " ").title()


def list_club_teams() -> list[ClubTeam]:
    """Return the five fixed teams plus any custom folders already created."""

    teams = list(DEFAULT_CLUB_TEAMS)
    if not TEAMS_ROOT.is_dir():
        return teams
    custom = []
    for path in TEAMS_ROOT.iterdir():
        if not path.is_dir() or path.name.startswith(".") or path.name in _DEFAULT_BY_SLUG:
            continue
        custom.append(ClubTeam(path.name, team_name(path.name), fixed=False))
    return teams + sorted(custom, key=lambda item: item.name.casefold())


def ensure_team_workspace(value: str | ClubTeam) -> Path:
    """Create and return all standard directories for one club category."""

    root = TEAMS_ROOT / team_slug(value)
    for directory in TEAM_DIRECTORIES:
        (root / directory).mkdir(parents=True, exist_ok=True)
    return root


def ensure_club_workspace(extra_teams: list[str] | tuple[str, ...] | None = None) -> list[ClubTeam]:
    """Create the fixed five-team layout and return available categories.

    ``extra_teams`` is intentionally supported so a sixth category can be
    added later without changing the application code.  Custom categories are
    also discovered automatically when a folder is created under
    ``club_data/equipos``.
    """

    TEAMS_ROOT.mkdir(parents=True, exist_ok=True)
    for team in DEFAULT_CLUB_TEAMS:
        ensure_team_workspace(team)
    for extra in extra_teams or []:
        ensure_team_workspace(extra)
    for directory in COMBINED_DIRECTORIES:
        (COMBINED_TRAINING_ROOT / directory).mkdir(parents=True, exist_ok=True)
    return list_club_teams()


def team_directory(value: str | ClubTeam, directory: str) -> Path:
    """Return one standard directory for a category, creating it if needed."""

    if directory not in TEAM_DIRECTORIES:
        raise ValueError(f"Directorio de equipo no válido: {directory}")
    return ensure_team_workspace(value) / directory


def combined_training_directory(directory: str) -> Path:
    """Return one directory for a model trained with all club categories."""

    if directory not in COMBINED_DIRECTORIES:
        raise ValueError(f"Directorio de entrenamiento no válido: {directory}")
    ensure_club_workspace()
    return COMBINED_TRAINING_ROOT / directory


__all__ = [
    "CLUB_ROOT",
    "COMBINED_TRAINING_ROOT",
    "DEFAULT_CLUB_TEAMS",
    "ClubTeam",
    "PROJECT_ROOT",
    "TEAMS_ROOT",
    "combined_training_directory",
    "ensure_club_workspace",
    "ensure_team_workspace",
    "list_club_teams",
    "slugify_team",
    "team_directory",
    "team_name",
    "team_slug",
]
