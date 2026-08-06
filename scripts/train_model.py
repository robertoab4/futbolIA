"""Train a club detector and publish versioned weights to the central catalog."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import getpass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import ultralytics
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CENTRAL_WEIGHTS_DIR = (
    PROJECT_ROOT
    / "club_data"
    / "entrenamiento"
    / "combinado"
    / "runs"
    / "futbol_club_deteccion_v1_yolo11n"
    / "weights"
)
DEFAULT_DATA = (
    PROJECT_ROOT
    / "club_data"
    / "entrenamiento"
    / "combinado"
    / "dataset"
    / "futbol-club-deteccion.v1-primera-version"
    / "data.yaml"
)
DEFAULT_BASE_MODEL = CENTRAL_WEIGHTS_DIR / "BASE_yolo11n.pt"
TRAINING_RUNS_DIR = CENTRAL_WEIGHTS_DIR.parent.parent / "_training_runs"
REGISTRY_PATH = CENTRAL_WEIGHTS_DIR / "model_registry.json"
VERSION_PATTERN = re.compile(r"DATASET_(v\d+)_yolo11n_best\.pt$", re.IGNORECASE)
ROBOFLOW_PYTHON = PROJECT_ROOT / ".venv-roboflow" / "Scripts" / "python.exe"


def normalize_version(value: str) -> str:
    normalized = value.strip().lower()
    if not normalized.startswith("v"):
        normalized = f"v{normalized}"
    if not re.fullmatch(r"v\d+", normalized):
        raise ValueError("La versión debe tener el formato v1, v2, v3...")
    return normalized


def next_dataset_version() -> str:
    versions = []
    for path in CENTRAL_WEIGHTS_DIR.glob("DATASET_v*_yolo11n_best.pt"):
        match = VERSION_PATTERN.match(path.name)
        if match:
            versions.append(int(match.group(1)[1:]))
    return f"v{max(versions, default=0) + 1}"


def latest_trained_model() -> Path | None:
    candidates: list[tuple[int, Path]] = []
    for path in CENTRAL_WEIGHTS_DIR.glob("DATASET_v*_yolo11n_best.pt"):
        match = VERSION_PATTERN.match(path.name)
        if match:
            candidates.append((int(match.group(1)[1:]), path))
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


def load_registry() -> dict[str, object]:
    if not REGISTRY_PATH.is_file():
        return {"catalog_version": 1, "models": {}}
    try:
        payload = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"No se puede leer el registro de modelos: {REGISTRY_PATH}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("models"), dict):
        raise RuntimeError(f"El registro de modelos no tiene un formato válido: {REGISTRY_PATH}")
    return payload


def save_registry(payload: dict[str, object]) -> None:
    REGISTRY_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def roboflow_metadata_from_yaml(data_path: Path) -> dict[str, str]:
    """Read non-secret workspace, project and dataset version identifiers."""

    try:
        contents = data_path.read_text(encoding="utf-8")
    except OSError:
        return {}
    metadata: dict[str, str] = {}
    for key in ("workspace", "project", "version"):
        match = re.search(rf"(?m)^\s*{key}:\s*['\"]?([^'\"\s#]+)", contents)
        if match:
            metadata[key] = match.group(1)
    return metadata


def validate_roboflow_preflight(data_path: Path, skip_upload: bool) -> None:
    """Fail before GPU training when mandatory publication cannot run."""

    if skip_upload:
        return
    if not ROBOFLOW_PYTHON.is_file():
        raise RuntimeError(
            "No existe .venv-roboflow. Créalo e instala requirements-roboflow.txt "
            "antes de entrenar, o usa --skip-roboflow-upload conscientemente."
        )
    if not os.getenv("ROBOFLOW_API_KEY") and sys.stdin.isatty():
        entered_key = getpass.getpass(
            "Clave privada de Roboflow (entrada oculta; no se guardará): "
        ).strip()
        if entered_key:
            os.environ["ROBOFLOW_API_KEY"] = entered_key
    if not os.getenv("ROBOFLOW_API_KEY"):
        raise RuntimeError(
            "Falta ROBOFLOW_API_KEY. Configúrala en esta sesión antes de entrenar "
            "o ejecuta el comando desde un terminal interactivo para introducirla "
            "de forma oculta. La clave nunca se guarda en el registro."
        )
    inferred = roboflow_metadata_from_yaml(data_path)
    workspace = os.getenv("ROBOFLOW_WORKSPACE") or inferred.get("workspace")
    project = os.getenv("ROBOFLOW_PROJECT") or inferred.get("project")
    version_id = os.getenv("ROBOFLOW_VERSION_ID") or inferred.get("version")
    if not workspace or not project or not version_id:
        raise RuntimeError(
            "El data.yaml no contiene workspace/project/version de Roboflow y "
            "tampoco están definidas las variables ROBOFLOW correspondientes."
        )


def roboflow_upload_command(model_path: Path) -> list[str]:
    return [
        str(ROBOFLOW_PYTHON),
        "-m",
        "scripts.upload_model_to_roboflow",
        "--model",
        str(model_path),
        "--allow-unsupported",
    ]


def mark_upload_failure(model_path: Path, return_code: int) -> None:
    registry = load_registry()
    models = registry.setdefault("models", {})
    if not isinstance(models, dict):
        raise RuntimeError("El registro de modelos no contiene un catálogo válido.")
    metadata = models.setdefault(model_path.name, {})
    if not isinstance(metadata, dict):
        metadata = {}
        models[model_path.name] = metadata
    metadata["roboflow_upload"] = {
        "status": "failed",
        "return_code": int(return_code),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    save_registry(registry)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Entrena/fine-tunea el detector de fútbol y guarda los pesos finales en la carpeta central."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Ruta al data.yaml combinado.")
    parser.add_argument(
        "--base-model",
        "--model",
        dest="base_model",
        type=Path,
        default=None,
        help="Peso inicial. Por defecto usa el mejor modelo DATASET_vN; si no existe, BASE_yolo11n.pt.",
    )
    parser.add_argument("--version", default=None, help="Versión del dataset/modelo: v1, v2, v3... (se infiere si se omite).")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0", help="0 para la primera GPU NVIDIA, cpu para procesador.")
    parser.add_argument(
        "--name",
        default=None,
        help="Nombre temporal del experimento. Los pesos publicados mantienen el nombre DATASET_vN_yolo11n_*.pt.",
    )
    parser.add_argument(
        "--skip-roboflow-upload",
        action="store_true",
        help=(
            "No publica el BEST en Roboflow. Es una excepción explícita; "
            "por defecto la subida y su comprobación previa son obligatorias."
        ),
    )
    args = parser.parse_args()

    data_path = args.data.expanduser().resolve()
    if not data_path.is_file():
        raise FileNotFoundError(f"No existe data.yaml: {data_path}")
    validate_roboflow_preflight(data_path, args.skip_roboflow_upload)

    CENTRAL_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    version = normalize_version(args.version) if args.version else next_dataset_version()
    default_source = latest_trained_model() or DEFAULT_BASE_MODEL
    source_model = (args.base_model or default_source).expanduser().resolve()
    if not source_model.is_file():
        raise FileNotFoundError(f"No existe el modelo inicial: {source_model}")

    published_best = CENTRAL_WEIGHTS_DIR / f"DATASET_{version}_yolo11n_best.pt"
    published_last = CENTRAL_WEIGHTS_DIR / f"DATASET_{version}_yolo11n_last.pt"
    if published_best.exists() or published_last.exists():
        raise FileExistsError(
            f"La versión {version} ya existe en {CENTRAL_WEIGHTS_DIR}. Usa otra versión para no sobrescribir modelos."
        )

    run_name = args.name or f"futbol_club_deteccion_{version}_yolo11n"
    run_dir = TRAINING_RUNS_DIR / run_name
    if run_dir.exists():
        raise FileExistsError(f"Ya existe el experimento temporal: {run_dir}. Usa --name distinto.")

    print(f"Modelo inicial: {source_model}")
    print(f"Dataset: {data_path}")
    print(f"Versión de salida: {version}")
    print("Modo: fine-tuning con el mejor modelo anterior; no se reanuda el optimizador de una ejecución antigua.")

    model = YOLO(str(source_model))
    model.train(
        data=str(data_path),
        epochs=max(1, int(args.epochs)),
        imgsz=max(32, int(args.imgsz)),
        batch=max(1, int(args.batch)),
        device=args.device,
        workers=0,
        project=str(TRAINING_RUNS_DIR),
        name=run_name,
        exist_ok=False,
        patience=30,
        pretrained=True,
        cache=False,
        plots=True,
    )

    run_weights = run_dir / "weights"
    trained_best = run_weights / "best.pt"
    trained_last = run_weights / "last.pt"
    if not trained_best.is_file() or not trained_last.is_file():
        raise FileNotFoundError(f"El entrenamiento no generó best.pt y last.pt en {run_weights}")
    shutil.move(str(trained_best), str(published_best))
    shutil.move(str(trained_last), str(published_last))
    # Los pesos publicables viven únicamente en CENTRAL_WEIGHTS_DIR. El resto del
    # experimento conserva métricas, gráficas y logs, pero no duplica archivos .pt.
    for temporary_weight in run_weights.glob("*.pt"):
        temporary_weight.unlink()

    registry = load_registry()
    models = registry.setdefault("models", {})
    if not isinstance(models, dict):
        raise RuntimeError("El registro de modelos no contiene un catálogo válido.")
    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    models[published_best.name] = {
        "kind": "trained",
        "dataset_version": version,
        "dataset_name": data_path.parent.name,
        "checkpoint": "best",
        "source_model": source_model.name,
        "experiment": run_name,
        "trained_at_utc": trained_at,
        "epochs": int(args.epochs),
        "imgsz": int(args.imgsz),
        "batch": int(args.batch),
        "device": str(args.device),
        "ultralytics_version": str(ultralytics.__version__),
        "data_yaml": str(data_path),
    }
    models[published_last.name] = {
        "kind": "trained",
        "dataset_version": version,
        "dataset_name": data_path.parent.name,
        "checkpoint": "last",
        "source_model": source_model.name,
        "experiment": run_name,
        "trained_at_utc": trained_at,
        "ultralytics_version": str(ultralytics.__version__),
    }
    save_registry(registry)

    print(f"Modelo best publicado: {published_best}")
    print(f"Modelo last publicado: {published_last}")
    print(f"Registro: {REGISTRY_PATH}")
    if args.skip_roboflow_upload:
        print("Roboflow: subida omitida explícitamente con --skip-roboflow-upload.")
        return

    print("Roboflow: publicando automáticamente el BEST como nuevo modelo de Label Assist...")
    completed = subprocess.run(
        roboflow_upload_command(published_best),
        cwd=str(PROJECT_ROOT),
        check=False,
    )
    if completed.returncode != 0:
        mark_upload_failure(published_best, completed.returncode)
        raise RuntimeError(
            "El entrenamiento terminó y los pesos están guardados, pero la subida "
            f"a Roboflow falló con código {completed.returncode}. Reintenta con "
            "scripts.upload_model_to_roboflow."
        )
    print("Roboflow: BEST publicado y registrado correctamente.")


if __name__ == "__main__":
    main()
