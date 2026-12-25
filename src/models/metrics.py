"""
Métricas de evaluación
======================
Definiciones usadas en el informe (sección de métricas) y en el notebook de
evaluación. Todas operan sobre vectores de enteros (índices de QUALITY_CLASSES).

Para K clases, con matriz de confusión C (C[i, j] = reales i predichos como j):

    precision_k = C[k,k] / sum_i C[i,k]        recall_k = C[k,k] / sum_j C[k,j]
    F1_k        = 2 * precision_k * recall_k / (precision_k + recall_k)
    F1_macro    = (1/K) * sum_k F1_k
    costo medio = sum_ij C[i,j] * W[i,j] / sum_ij C[i,j]      (W = COST_MATRIX)
    MAE ordinal = media de |real - predicho| sobre el orden Premium < Estándar < Descarte
"""

from __future__ import annotations

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.config import COST_MATRIX, QUALITY_CLASSES


def confusion(y_true, y_pred, n_classes: int | None = None) -> np.ndarray:
    k = n_classes or len(QUALITY_CLASSES)
    return confusion_matrix(y_true, y_pred, labels=list(range(k)))


def summary(y_true, y_pred) -> dict:
    """Accuracy, precisión/recall/F1 por clase y macro, y matriz de confusión."""
    k = len(QUALITY_CLASSES)
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(k)), zero_division=0)
    cm = confusion(y_true, y_pred, k)
    return {
        "accuracy": float(np.trace(cm) / cm.sum()),
        "f1_macro": float(f.mean()),
        "precision": dict(zip(QUALITY_CLASSES, map(float, p))),
        "recall": dict(zip(QUALITY_CLASSES, map(float, r))),
        "f1": dict(zip(QUALITY_CLASSES, map(float, f))),
        "confusion": cm,
    }


def expected_cost(cm: np.ndarray, cost=None) -> float:
    """Costo medio por imagen bajo la matriz de costos (por defecto COST_MATRIX)."""
    w = np.asarray(COST_MATRIX if cost is None else cost, dtype=float)
    return float((cm * w).sum() / cm.sum())


def ordinal_mae(y_true, y_pred) -> float:
    """Error absoluto medio sobre el orden de las clases (0 = sin error)."""
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def mcnemar_exact(y_true, pred_a, pred_b) -> dict:
    """Prueba exacta de McNemar entre dos clasificadores sobre el mismo test.

    b = casos que A acierta y B falla; c = A falla y B acierta. Bajo H0 (mismo
    error), b ~ Binomial(b + c, 1/2). Devuelve p-valor bilateral.
    """
    y = np.asarray(y_true)
    a_ok = np.asarray(pred_a) == y
    b_ok = np.asarray(pred_b) == y
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    n = b + c
    p = 1.0 if n == 0 else float(binomtest(min(b, c), n, 0.5).pvalue)
    return {"b": b, "c": c, "p_value": p}


def bootstrap_ci(y_true, y_pred, metric, n_boot: int = 2000, seed: int = 42,
                 alpha: float = 0.05, groups=None) -> tuple[float, float]:
    """Intervalo de confianza percentil (1-alpha) por bootstrap.

    Con `groups` (group_id de casi-duplicados) se remuestrean GRUPOS completos, que
    es lo correcto cuando el test contiene ráfagas de la misma fruta: remuestrear
    imágenes sueltas subestimaría la incertidumbre. Sin `groups` remuestrea imágenes.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true)
    p = np.asarray(y_pred)
    n = len(y)
    if groups is None:
        draws = (rng.integers(0, n, n) for _ in range(n_boot))
    else:
        g = np.asarray(groups)
        uniq, inv = np.unique(g, return_inverse=True)
        members = [np.flatnonzero(inv == k) for k in range(len(uniq))]
        draws = (np.concatenate([members[k] for k in rng.integers(0, len(uniq), len(uniq))])
                 for _ in range(n_boot))
    vals = [metric(y[i], p[i]) for i in draws]
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def paired_bootstrap_diff(y_true, pred_a, pred_b, metric, n_boot: int = 2000,
                          seed: int = 42, groups=None) -> dict:
    """Diferencia metric(A) - metric(B) con IC bootstrap pareado (mismas imágenes)."""
    rng = np.random.default_rng(seed)
    y, a, b = map(np.asarray, (y_true, pred_a, pred_b))
    n = len(y)
    if groups is None:
        draws = [rng.integers(0, n, n) for _ in range(n_boot)]
    else:
        uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
        members = [np.flatnonzero(inv == k) for k in range(len(uniq))]
        draws = [np.concatenate([members[k] for k in rng.integers(0, len(uniq), len(uniq))])
                 for _ in range(n_boot)]
    d = np.array([metric(y[i], a[i]) - metric(y[i], b[i]) for i in draws])
    lo, hi = np.quantile(d, [0.025, 0.975])
    return {"diff": float(metric(y, a) - metric(y, b)), "ci": (float(lo), float(hi)),
            "significant": bool(lo > 0 or hi < 0)}


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Intervalo exacto (Clopper-Pearson) para una proporción k/n."""
    from scipy.stats import beta
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def cramers_v(table) -> tuple[float, float, int, float]:
    """(V de Cramér, χ², grados de libertad, p) de una tabla de contingencia."""
    from scipy.stats import chi2_contingency
    t = np.asarray(table)
    chi2, p, dof, _ = chi2_contingency(t)
    v = float(np.sqrt(chi2 / (t.sum() * (min(t.shape) - 1))))
    return v, float(chi2), int(dof), float(p)


def extended_summary(y_true, y_pred, proba=None) -> dict:
    """Exactitud balanceada, MCC, kappa cuadrático y AUC uno contra el resto."""
    from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score,
                                 matthews_corrcoef, roc_auc_score)
    out = {"balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
           "mcc": float(matthews_corrcoef(y_true, y_pred)),
           "kappa_cuadratico": float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))}
    if proba is not None and len(np.unique(y_true)) == proba.shape[1]:
        p = proba / proba.sum(1, keepdims=True)
        out["auc_ovr"] = float(roc_auc_score(y_true, p, multi_class="ovr", average="macro"))
    return out


def min_cost_decision(proba, cost=None) -> np.ndarray:
    """Regla de Bayes: argmin_j sum_k P(k|x) * W[k, j]."""
    w = np.asarray(COST_MATRIX if cost is None else cost, dtype=float)
    return np.argmin(np.asarray(proba) @ w, axis=1)


def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Intervalo de Wilson para una proporción k/n."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (0.0 if k == 0 else float(max(0.0, mid - half)),
            1.0 if k == n else float(min(1.0, mid + half)))


def holm(p_values) -> list[float]:
    """p-valores ajustados por Holm para comparaciones múltiples."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()
