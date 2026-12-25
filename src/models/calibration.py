"""
Calibración y abstención
========================
Una probabilidad útil para decidir cuándo NO clasificar debe estar calibrada:
entre las predicciones con confianza ~0,8, aproximadamente el 80 % debe acertar.

    ECE = sum_b (n_b / N) * |acc_b - conf_b|        (b = intervalos de confianza)

La cobertura es la fracción de imágenes que el sistema acepta clasificar y el
riesgo selectivo es el error sobre ellas; subir el umbral baja la cobertura y el
riesgo.
"""

from __future__ import annotations

import numpy as np


def _conf_pred(proba):
    proba = np.asarray(proba, dtype=float)
    return proba.max(1), proba.argmax(1)


def reliability_bins(y_true, proba, n_bins: int = 10) -> dict:
    """Confianza media, exactitud y conteo por intervalo de confianza."""
    conf, pred = _conf_pred(proba)
    ok = (pred == np.asarray(y_true)).astype(float)
    edges = np.linspace(1.0 / proba.shape[1], 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    out = {"conf": [], "acc": [], "n": []}
    for b in range(n_bins):
        m = idx == b
        out["n"].append(int(m.sum()))
        out["conf"].append(float(conf[m].mean()) if m.any() else float("nan"))
        out["acc"].append(float(ok[m].mean()) if m.any() else float("nan"))
    return out


def ece(y_true, proba, n_bins: int = 10) -> float:
    """Error de calibración esperado (menor es mejor)."""
    r = reliability_bins(y_true, proba, n_bins)
    n = np.asarray(r["n"], dtype=float)
    gap = np.abs(np.asarray(r["acc"]) - np.asarray(r["conf"]))
    return float(np.nansum(n * gap) / n.sum())


def brier(y_true, proba) -> float:
    """Puntaje de Brier multiclase (media del error cuadrático de las probabilidades)."""
    proba = np.asarray(proba, dtype=float)
    onehot = np.eye(proba.shape[1])[np.asarray(y_true)]
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


def risk_coverage(y_true, proba, thresholds=None) -> dict:
    """Cobertura y riesgo selectivo para cada umbral de confianza."""
    conf, pred = _conf_pred(proba)
    wrong = (pred != np.asarray(y_true))
    if thresholds is None:
        thresholds = np.linspace(0.34, 0.99, 66)
    cov, risk = [], []
    for t in thresholds:
        m = conf >= t
        cov.append(float(m.mean()))
        risk.append(float(wrong[m].mean()) if m.any() else 0.0)
    return {"threshold": list(map(float, thresholds)), "coverage": cov, "risk": risk}


def pick_threshold(y_true, proba, max_risk: float = 0.05, min_coverage: float = 0.0) -> float:
    """Menor umbral cuyo riesgo selectivo es <= max_risk (se calcula en VALIDACIÓN).

    Devuelve 1.0 si ningún umbral cumple (el sistema se abstendría siempre).
    """
    rc = risk_coverage(y_true, proba)
    for t, c, r in zip(rc["threshold"], rc["coverage"], rc["risk"]):
        if r <= max_risk and c >= min_coverage:
            return float(t)
    return 1.0


def temperature_scale(logits_or_logproba, y_true, grid=None) -> float:
    """Temperatura T>0 que minimiza la entropía cruzada de softmax(z/T) (en validación)."""
    z = np.asarray(logits_or_logproba, dtype=float)
    y = np.asarray(y_true)
    grid = np.linspace(0.3, 4.0, 75) if grid is None else grid
    best, best_t = np.inf, 1.0
    for t in grid:
        s = z / t
        s = s - s.max(1, keepdims=True)
        lp = s - np.log(np.exp(s).sum(1, keepdims=True))
        nll = -lp[np.arange(len(y)), y].mean()
        if nll < best:
            best, best_t = nll, float(t)
    return best_t


def calibrated(proba, temperature: float) -> np.ndarray:
    """softmax(log p / T) y proyección ordinal: la forma en que decide la aplicación."""
    from src.models.ordinal import unimodal_projection

    z = np.log(np.clip(np.asarray(proba, dtype=float), 1e-9, 1.0)) / temperature
    z -= z.max(1, keepdims=True)
    q = np.exp(z)
    return unimodal_projection(q / q.sum(1, keepdims=True))
