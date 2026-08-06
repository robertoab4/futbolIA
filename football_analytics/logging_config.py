"""Project logging with a persistent Windows-friendly file."""

from __future__ import annotations

import logging
from pathlib import Path


def configure_logging(project_root: str | Path) -> Path:
    log_dir = Path(project_root) / "outputs" / "_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "futbol_analytics.log"
    root = logging.getLogger("football_analytics")
    if not root.handlers:
        root.setLevel(logging.INFO)
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)
    return log_path
