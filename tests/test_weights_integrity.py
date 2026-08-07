import hashlib
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def test_existing_model_weights_match_pre_change_manifest():
    """Verify every locally available weight is byte-for-byte unchanged."""

    manifest = json.loads((Path(__file__).with_name("model_weight_hashes.json")).read_text(encoding="utf-8"))
    available = [(ROOT / relative, expected) for relative, expected in manifest.items() if (ROOT / relative).is_file()]
    if not available:
        pytest.skip("Los pesos se distribuyen fuera de Git y no están presentes en este entorno.")
    mismatches = []
    for path, expected in available:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            mismatches.append(str(path.relative_to(ROOT)))
    assert not mismatches, f"Pesos modificados: {mismatches}"
