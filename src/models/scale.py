"""
Tamaño en centímetros a partir de una medida de referencia
=========================================================
Con la cámara a una distancia fija, el diámetro en cm es proporcional al
diámetro normalizado: d_cm = k * d_norm. `k` se estima con frutas medidas con
regla (mediana de los cocientes) y solo vale para esa distancia y ese encuadre.
"""

from __future__ import annotations

import numpy as np


def fit_factor(diameter_norm, cm) -> float:
    d, c = np.asarray(diameter_norm, float), np.asarray(cm, float)
    ok = np.isfinite(d) & np.isfinite(c) & (d > 0)
    return float(np.median(c[ok] / d[ok]))


def leave_one_object_out(diameter_norm, cm, objects) -> dict:
    """Error al predecir cada fruta con un factor estimado sin sus propias fotos."""
    d, c, obj = np.asarray(diameter_norm, float), np.asarray(cm, float), np.asarray(objects)
    err = []
    for o in np.unique(obj):
        test = obj == o
        if test.all():
            continue
        err.extend(fit_factor(d[~test], c[~test]) * d[test] - c[test])
    err = np.asarray(err)
    return {"n": int(len(err)), "objects": int(len(np.unique(obj))),
            "mae_cm": float(np.abs(err).mean()) if len(err) else float("nan"),
            "bias_cm": float(err.mean()) if len(err) else float("nan")}
