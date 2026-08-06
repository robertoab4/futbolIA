import football_analytics.club as club


def test_fixed_club_teams_and_standard_layout(tmp_path, monkeypatch):
    teams_root = tmp_path / "club_data" / "equipos"
    combined_root = tmp_path / "club_data" / "entrenamiento" / "combinado"
    monkeypatch.setattr(club, "TEAMS_ROOT", teams_root)
    monkeypatch.setattr(club, "COMBINED_TRAINING_ROOT", combined_root)

    teams = club.ensure_club_workspace()

    assert [team.slug for team in teams[:5]] == ["infantil", "cadete", "juvenil", "aficionado", "femenino"]
    for team in teams[:5]:
        root = teams_root / team.slug
        assert all((root / directory).is_dir() for directory in club.TEAM_DIRECTORIES)
    assert all((combined_root / directory).is_dir() for directory in club.COMBINED_DIRECTORIES)


def test_custom_sixth_team_is_discovered(tmp_path, monkeypatch):
    monkeypatch.setattr(club, "TEAMS_ROOT", tmp_path / "equipos")
    monkeypatch.setattr(club, "COMBINED_TRAINING_ROOT", tmp_path / "combinado")

    club.ensure_club_workspace(["Segundo femenino"])
    teams = club.list_club_teams()

    custom = next(team for team in teams if team.slug == "segundo_femenino")
    assert custom.name == "Segundo Femenino"
    assert custom.fixed is False
    assert (club.TEAMS_ROOT / custom.slug / "videos").is_dir()


def test_team_labels_and_slugs_are_stable():
    assert club.team_slug("Fútbol Femenino") == "futbol_femenino"
    assert club.team_slug("Femenino") == "femenino"
    assert club.team_name("segundo_femenino") == "Segundo Femenino"
