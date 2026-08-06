"""Upload a central YOLO11 checkpoint to Roboflow for Label Assist.

The script intentionally keeps the API key out of command-line arguments.
Use ROBOFLOW_API_KEY in the environment and upload a versioned model whenever
possible, because Label Assist can then associate it with one dataset version.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import getpass
import json
import os
from pathlib import Path
import re
import sys


# Este script debe funcionar también dentro del entorno mínimo de Roboflow.
# Importar ``football_analytics.config`` ejecuta el ``__init__`` del paquete y
# arrastra el pipeline completo (pandas, supervision, OpenCV...), innecesario
# para subir un archivo .pt. Por eso la ruta central se resuelve aquí.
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


MAX_ROBOFLOW_YOLO11_ULTRALYTICS = (8, 3, 40)


def registry_path() -> Path:
    return CENTRAL_WEIGHTS_DIR / "model_registry.json"


def parse_version(value: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", value)[:3])


def default_model_path() -> Path:
    candidates = sorted(
        CENTRAL_WEIGHTS_DIR.glob("DATASET_v*_yolo11n_best.pt"),
        key=lambda path: int(re.search(r"DATASET_v(\d+)_", path.name, re.IGNORECASE).group(1)),
        reverse=True,
    )
    if candidates:
        return candidates[0]
    return CENTRAL_WEIGHTS_DIR / "BASE_yolo11n.pt"


def registry_metadata(model_path: Path) -> dict[str, object]:
    path = registry_path()
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    models = payload.get("models", {}) if isinstance(payload, dict) else {}
    metadata = models.get(model_path.name, {}) if isinstance(models, dict) else {}
    return metadata if isinstance(metadata, dict) else {}


def record_upload_status(
    model_path: Path,
    status: str,
    *,
    workspace: str | None = None,
    project: str | None = None,
    version_id: str | None = None,
    model_name: str | None = None,
    error_type: str | None = None,
) -> None:
    """Persist Roboflow publication state without storing credentials."""

    path = registry_path()
    if path.is_file():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {"catalog_version": 1, "models": {}}
    else:
        payload = {"catalog_version": 1, "models": {}}
    models = payload.setdefault("models", {})
    if not isinstance(models, dict):
        raise RuntimeError(f"Registro de modelos inválido: {path}")
    metadata = models.setdefault(model_path.name, {})
    if not isinstance(metadata, dict):
        metadata = {}
        models[model_path.name] = metadata
    upload = {
        "status": status,
        "workspace": workspace,
        "project": project,
        "version_id": str(version_id) if version_id is not None else None,
        "model_name": model_name,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if error_type:
        upload["error_type"] = error_type
    metadata["roboflow_upload"] = upload
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def infer_dataset_metadata(model_path: Path) -> dict[str, str]:
    """Infer Roboflow identifiers from the data.yaml recorded for a model."""

    metadata = registry_metadata(model_path)
    data_yaml_value = metadata.get("data_yaml")
    if not data_yaml_value:
        return {}
    data_yaml = Path(str(data_yaml_value)).expanduser()
    if not data_yaml.is_file():
        return {}
    try:
        contents = data_yaml.read_text(encoding="utf-8")
    except OSError:
        return {}

    inferred: dict[str, str] = {}
    for key in ("workspace", "project", "version"):
        match = re.search(rf"(?m)^\s*{key}:\s*['\"]?([^'\"\s#]+)", contents)
        if match:
            inferred[key] = match.group(1)
    return inferred


def check_model_compatibility(model_path: Path, allow_unsupported: bool) -> None:
    metadata = registry_metadata(model_path)
    trained_version = str(metadata.get("ultralytics_version", "")).strip()
    if not trained_version:
        print("Aviso: no hay versión de Ultralytics registrada para este peso; comprueba la compatibilidad manualmente.")
        return
    if parse_version(trained_version) <= MAX_ROBOFLOW_YOLO11_ULTRALYTICS:
        print(f"Compatibilidad Roboflow: Ultralytics {trained_version}.")
        return
    message = (
        f"El modelo {model_path.name} fue entrenado con Ultralytics {trained_version}. "
        "Roboflow documenta YOLO11 con ultralytics<=8.3.40. "
        "Reentrena una versión compatible antes de subirlo o usa --allow-unsupported "
        "para intentar la subida bajo tu responsabilidad."
    )
    if not allow_unsupported:
        raise RuntimeError(message)
    print(f"AVISO: {message}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sube un peso YOLO11 al proyecto de Roboflow para usar Label Assist.")
    parser.add_argument("--model", type=Path, default=default_model_path(), help="Peso .pt de la carpeta central.")
    parser.add_argument("--workspace", default=os.getenv("ROBOFLOW_WORKSPACE"), help="Workspace ID de Roboflow.")
    parser.add_argument("--project", default=os.getenv("ROBOFLOW_PROJECT"), help="Project ID de Roboflow.")
    parser.add_argument(
        "--version-id",
        default=os.getenv("ROBOFLOW_VERSION_ID"),
        help="Versión numérica del dataset de Roboflow. Recomendado para Label Assist.",
    )
    parser.add_argument(
        "--model-name",
        default=os.getenv("ROBOFLOW_MODEL_NAME"),
        help="Nombre para un despliegue versionless; no necesario si usas --version-id.",
    )
    parser.add_argument(
        "--api-key-env",
        default="ROBOFLOW_API_KEY",
        help="Variable de entorno que contiene la clave privada, sin mostrarla en el terminal.",
    )
    parser.add_argument(
        "--allow-unsupported",
        action="store_true",
        help="Intenta subir un modelo entrenado con una versión no documentada por Roboflow.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Comprueba modelo, compatibilidad e identificadores sin subir nada ni necesitar la API key.",
    )
    args = parser.parse_args()

    model_path = args.model.expanduser().resolve()
    if not model_path.is_file() or model_path.suffix.lower() != ".pt":
        raise FileNotFoundError(f"No existe un peso .pt válido: {model_path}")
    try:
        model_path.relative_to(CENTRAL_WEIGHTS_DIR.resolve())
    except ValueError as exc:
        raise ValueError(f"El modelo debe estar dentro de la carpeta central: {CENTRAL_WEIGHTS_DIR}") from exc
    inferred = infer_dataset_metadata(model_path)
    workspace = args.workspace or inferred.get("workspace")
    project_id = args.project or inferred.get("project")
    version_id = args.version_id or inferred.get("version")
    if not workspace or not project_id:
        raise ValueError("Indica --workspace y --project, o define ROBOFLOW_WORKSPACE y ROBOFLOW_PROJECT.")
    if not version_id and not args.model_name:
        raise ValueError("Para subir el modelo usa --version-id (recomendado) o --model-name para versionless.")

    check_model_compatibility(model_path, args.allow_unsupported)
    print(f"Modelo: {model_path.name}")
    print(f"Workspace: {workspace}")
    print(f"Proyecto: {project_id}")
    if version_id:
        print(f"Dataset version: {version_id} (despliegue versionado, recomendado para Label Assist)")
    else:
        print(f"Modelo versionless: {args.model_name}")
    if args.dry_run:
        print("Comprobación correcta. No se ha realizado ninguna subida.")
        return

    api_key = os.getenv(args.api_key_env)
    if not api_key and sys.stdin.isatty():
        api_key = getpass.getpass(
            "Clave privada de Roboflow (entrada oculta; no se guardará): "
        ).strip()
    if not api_key:
        raise RuntimeError(
            f"Falta la clave privada. Define {args.api_key_env} o ejecuta el "
            "comando desde un terminal interactivo para introducirla de forma oculta."
        )
    try:
        from roboflow import Roboflow
    except ImportError as exc:
        raise RuntimeError(
            "Falta el SDK de Roboflow. Instálalo en un entorno Python 3.12 separado con requirements-roboflow.txt."
        ) from exc

    record_upload_status(
        model_path,
        "uploading",
        workspace=workspace,
        project=project_id,
        version_id=version_id,
        model_name=args.model_name,
    )
    try:
        rf = Roboflow(api_key=api_key)
        project = rf.workspace(workspace).project(project_id)
        if version_id:
            version = project.version(int(version_id))
            print(f"Subiendo {model_path.name} a {workspace}/{project_id} versión {version_id}...")
            result = version.deploy("yolov11", str(model_path.parent), model_path.name)
        else:
            workspace_client = rf.workspace(workspace)
            print(f"Subiendo {model_path.name} como modelo versionless {args.model_name}...")
            result = workspace_client.deploy_model(
                model_type="yolov11",
                model_path=str(model_path.parent),
                project_ids=[project_id],
                model_name=args.model_name,
                filename=model_path.name,
            )
    except Exception as exc:
        record_upload_status(
            model_path,
            "failed",
            workspace=workspace,
            project=project_id,
            version_id=version_id,
            model_name=args.model_name,
            error_type=type(exc).__name__,
        )
        raise RuntimeError(
            f"Roboflow rechazó o no pudo completar la subida de {model_path.name}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    record_upload_status(
        model_path,
        "uploaded",
        workspace=workspace,
        project=project_id,
        version_id=version_id,
        model_name=args.model_name,
    )
    print("Subida solicitada correctamente.")
    if result is not None:
        print(result)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
