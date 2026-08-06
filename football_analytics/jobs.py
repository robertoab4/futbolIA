"""Small in-process background queue for long annotated-video renders."""

from __future__ import annotations

import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd

from .corrections import DefensiveLineSelection
from .video_overlay import render_annotated_video


@dataclass(frozen=True)
class JobSnapshot:
    job_id: str
    status: str
    progress: float
    message: str
    output_path: str
    error: str | None = None


class RenderJobManager:
    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="futbol-render")
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, object]] = {}

    def submit(
        self,
        video_path: str | Path,
        tracks: pd.DataFrame,
        output_path: str | Path,
        fps: float,
        sample_stride: int,
        calibrated: bool,
        max_frames: int | None,
        include_map: bool = False,
        defensive_lines: list[DefensiveLineSelection] | None = None,
        pitch_length_m: float = 105.0,
        pitch_width_m: float = 68.0,
    ) -> str:
        job_id = uuid.uuid4().hex
        state: dict[str, object] = {
            "status": "queued",
            "progress": 0.0,
            "message": "En cola",
            "output_path": str(Path(output_path).resolve()),
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = state

        def progress(value: float, message: str) -> None:
            with self._lock:
                state["status"] = "running"
                state["progress"] = float(value)
                state["message"] = str(message)

        def work() -> None:
            try:
                progress(0.0, "Preparando el vídeo anotado")
                render_annotated_video(
                    video_path,
                    tracks.copy(),
                    output_path,
                    fps=fps,
                    sample_stride=sample_stride,
                    calibrated=calibrated,
                    max_frames=max_frames,
                    include_map=include_map,
                    defensive_lines=defensive_lines,
                    pitch_length_m=pitch_length_m,
                    pitch_width_m=pitch_width_m,
                    progress_callback=progress,
                )
                with self._lock:
                    state["status"] = "completed"
                    state["progress"] = 1.0
                    state["message"] = "Vídeo anotado terminado"
            except Exception as exc:
                with self._lock:
                    state["status"] = "failed"
                    state["message"] = "Falló la generación del vídeo"
                    state["error"] = f"{type(exc).__name__}: {exc}"

        future = self._executor.submit(work)
        state["future"] = future
        return job_id

    def snapshot(self, job_id: str) -> JobSnapshot | None:
        with self._lock:
            state = self._jobs.get(job_id)
            if state is None:
                return None
            return JobSnapshot(
                job_id=job_id,
                status=str(state["status"]),
                progress=float(state["progress"]),
                message=str(state["message"]),
                output_path=str(state["output_path"]),
                error=str(state["error"]) if state["error"] else None,
            )
