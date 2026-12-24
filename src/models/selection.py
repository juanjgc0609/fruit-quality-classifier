"""
Selección de modelos sin usar el conjunto de prueba
===================================================
Regla del proyecto: las variantes (p. ej. con/sin enriquecimiento Mixed) y los
hiperparámetros se eligen con VALIDACIÓN (GridSearchCV sobre train + F1-macro en
val). El test se evalúa UNA sola vez, con el modelo ya elegido.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from src.config import SEED


@dataclass
class Candidate:
    name: str
    estimator: object
    param_grid: dict
    X_train: np.ndarray
    y_train: np.ndarray
    groups: np.ndarray | None = None          # group_id de casi-duplicados (CV agrupada)
    sample_weight: np.ndarray | None = None
    best_params: dict = field(default_factory=dict)
    cv_f1: float = float("nan")
    val_f1: float = float("nan")
    model: object = None


def fit_candidates(cands: list[Candidate], X_val, y_val, cv: int = 5) -> list[Candidate]:
    """Ajusta cada candidato por rejilla (CV agrupada k=`cv` en train) y mide F1-macro en val.

    La CV usa StratifiedGroupKFold con `groups` (casi-duplicados): una CV aleatoria
    pondría ráfagas de la misma fruta en pliegues de entrenamiento y de validación
    e inflaría la puntuación con la que se eligen los hiperparámetros.
    """
    skf = StratifiedGroupKFold(cv, shuffle=True, random_state=SEED)
    for c in cands:
        gs = GridSearchCV(clone(c.estimator), c.param_grid, cv=skf,
                          scoring="f1_macro", n_jobs=1, refit=True)
        fit_kw = {} if c.sample_weight is None else {"sample_weight": c.sample_weight}
        gs.fit(c.X_train, c.y_train, groups=c.groups, **fit_kw)
        c.best_params, c.cv_f1, c.model = gs.best_params_, float(gs.best_score_), gs.best_estimator_
        c.val_f1 = float(f1_score(y_val, c.model.predict(X_val), average="macro"))
    return cands


def pick_best(cands: list[Candidate]) -> Candidate:
    """Devuelve el candidato con mayor F1-macro de VALIDACIÓN (desempate por CV)."""
    return max(cands, key=lambda c: (c.val_f1, c.cv_f1))
