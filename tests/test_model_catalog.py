from pathlib import Path
import json

import pytest

import scripts.train_model as train_model
import scripts.upload_model_to_roboflow as upload_model
from app import preferred_model_path


def test_normalize_version_accepts_v_prefix_and_rejects_invalid() -> None:
    assert train_model.normalize_version("v2") == "v2"
    assert train_model.normalize_version("3") == "v3"
    with pytest.raises(ValueError):
        train_model.normalize_version("version-4")


def test_next_dataset_version_uses_highest_central_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train_model, "CENTRAL_WEIGHTS_DIR", tmp_path)
    (tmp_path / "DATASET_v1_yolo11n_best.pt").touch()
    (tmp_path / "DATASET_v4_yolo11n_best.pt").touch()
    (tmp_path / "DATASET_v2_yolo11n_last.pt").touch()
    assert train_model.next_dataset_version() == "v5"


def test_latest_trained_model_returns_best_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train_model, "CENTRAL_WEIGHTS_DIR", tmp_path)
    old = tmp_path / "DATASET_v1_yolo11n_best.pt"
    newest = tmp_path / "DATASET_v2_yolo11n_best.pt"
    old.touch()
    newest.touch()
    assert train_model.latest_trained_model() == newest


def test_app_prefers_newest_dataset_best_checkpoint(tmp_path: Path) -> None:
    models = [
        tmp_path / "BASE_yolo11n.pt",
        tmp_path / "DATASET_v2_yolo11n_best.pt",
        tmp_path / "DATASET_v3_yolo11n_last.pt",
        tmp_path / "DATASET_v3_yolo11n_best.pt",
    ]
    assert preferred_model_path(models) == models[-1]


def test_infer_dataset_metadata_from_registered_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(upload_model, "CENTRAL_WEIGHTS_DIR", tmp_path)
    model = tmp_path / "DATASET_v2_yolo11n_best.pt"
    model.touch()
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(
        "roboflow:\n  workspace: demo-workspace\n  project: demo-project\n  version: 2\n",
        encoding="utf-8",
    )
    (tmp_path / "model_registry.json").write_text(
        json.dumps({"models": {model.name: {"data_yaml": str(data_yaml)}}}),
        encoding="utf-8",
    )
    assert upload_model.infer_dataset_metadata(model) == {
        "workspace": "demo-workspace",
        "project": "demo-project",
        "version": "2",
    }


def test_training_requires_roboflow_key_before_gpu_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(
        "roboflow:\n  workspace: demo-workspace\n  project: demo-project\n  version: 4\n",
        encoding="utf-8",
    )
    uploader_python = tmp_path / "python.exe"
    uploader_python.touch()
    monkeypatch.setattr(train_model, "ROBOFLOW_PYTHON", uploader_python)
    monkeypatch.delenv("ROBOFLOW_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="ROBOFLOW_API_KEY"):
        train_model.validate_roboflow_preflight(data_yaml, skip_upload=False)

    train_model.validate_roboflow_preflight(data_yaml, skip_upload=True)


def test_automatic_upload_command_uses_best_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uploader_python = tmp_path / "python.exe"
    model = tmp_path / "DATASET_v4_yolo11n_best.pt"
    monkeypatch.setattr(train_model, "ROBOFLOW_PYTHON", uploader_python)
    command = train_model.roboflow_upload_command(model)
    assert command[:3] == [str(uploader_python), "-m", "scripts.upload_model_to_roboflow"]
    assert command[command.index("--model") + 1] == str(model)
    assert "--allow-unsupported" in command


def test_successful_roboflow_upload_is_recorded_without_api_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(upload_model, "CENTRAL_WEIGHTS_DIR", tmp_path)
    model = tmp_path / "DATASET_v4_yolo11n_best.pt"
    model.touch()
    (tmp_path / "model_registry.json").write_text(
        json.dumps({"catalog_version": 1, "models": {model.name: {"kind": "trained"}}}),
        encoding="utf-8",
    )
    upload_model.record_upload_status(
        model,
        "uploaded",
        workspace="demo-workspace",
        project="demo-project",
        version_id="4",
    )
    payload = json.loads((tmp_path / "model_registry.json").read_text(encoding="utf-8"))
    status = payload["models"][model.name]["roboflow_upload"]
    assert status["status"] == "uploaded"
    assert status["version_id"] == "4"
    assert "api_key" not in json.dumps(status).lower()
