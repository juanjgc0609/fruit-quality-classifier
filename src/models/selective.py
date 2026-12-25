"""
Decisión automática con error acotado
=====================================
El sistema no reemplaza a la persona en todos los casos: decide solo donde puede
garantizar un error bajo y le pasa el resto. Lo útil es medir cuánto trabajo quita.

`certified_threshold` busca el umbral de confianza más bajo cuyo error, con confianza
1 − δ, no supera α. Recorre los umbrales del más estricto al más permisivo y se detiene
en el primero que falla (prueba en secuencia fija, que controla el error de haber
mirado varios umbrales). La cota es la de Clopper-Pearson.

La garantía vale para fotos como las de calibración. Con otra cámara o fruta hay que
volver a calibrar.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import beta


def upper_bound(k: int, n: int, delta: float = 0.05) -> float:
    """Cota superior unilateral exacta de una proporción k/n."""
    if n == 0 or k >= n:
        return 1.0
    return float(beta.ppf(1 - delta, k + 1, n - k))


def certified_threshold(confidence, wrong, alpha: float = 0.05, delta: float = 0.05,
                        groups=None, grid=None) -> float | None:
    """Umbral certificado, o None si ninguno cumple.

    Con `groups` cada grupo de tomas parecidas cuenta una vez, y como error si falla en
    alguna de sus fotos aceptadas: las tomas de una misma fruta no son independientes.
    """
    confidence, wrong = np.asarray(confidence, float), np.asarray(wrong, bool)
    groups = np.arange(len(wrong)) if groups is None else np.asarray(groups)
    grid = np.arange(0.99, 0.33, -0.01) if grid is None else grid
    best = None
    for t in grid:
        accepted = confidence >= t
        n = len(np.unique(groups[accepted]))
        k = len(np.unique(groups[accepted & wrong]))
        if n and upper_bound(k, n, delta) <= alpha:
            best = float(t)
        elif upper_bound(0, n, delta) <= alpha or best is not None:
            break                     # había muestra suficiente y no cumplió
    return best


def workload(confidence, wrong, threshold: float | None) -> dict:
    """Fracción que se decide sin revisión y error en ella."""
    accepted = np.zeros(len(wrong), bool) if threshold is None else np.asarray(confidence) >= threshold
    k, n = int(np.sum(np.asarray(wrong)[accepted])), int(accepted.sum())
    return {"automatico": float(accepted.mean()) if len(accepted) else 0.0, "n": n, "errores": k,
            "error": k / n if n else float("nan"), "cota_superior_95": upper_bound(k, n)}
