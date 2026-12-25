"""
Registro de aperturas del conjunto de prueba
============================================
Cada evaluación en test anota las huellas SHA-256 de los manifests y de los
modelos. Si se vuelve a evaluar la misma partición con modelos distintos, queda
registrado: las cifras posteriores ya no son de un test sin ver.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from src.data.audit import file_sha256


def fingerprint(paths) -> dict[str, str]:
    return {Path(p).name: file_sha256(p) for p in paths if Path(p).exists()}


def record_test_opening(log_path, data_files, model_files) -> int:
    """Anota la apertura y devuelve cuántas versiones distintas de los modelos
    han visto ya esta partición (1 = test sin reutilizar)."""
    log_path = Path(log_path)
    log = json.loads(log_path.read_text()) if log_path.exists() else []
    data, models = fingerprint(data_files), fingerprint(model_files)
    log.append({"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "data": data, "models": models})
    log_path.write_text(json.dumps(log, indent=1))
    return len({json.dumps(e["models"], sort_keys=True) for e in log if e["data"] == data})
