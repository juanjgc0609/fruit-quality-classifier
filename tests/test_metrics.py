import numpy as np
import pytest
from sklearn.metrics import f1_score

from src.models.metrics import bootstrap_ci, expected_cost, mcnemar_exact, ordinal_mae, summary


def test_summary_matches_hand_computation():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 2])
    p = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 0])
    s = summary(y, p)
    assert s["accuracy"] == pytest.approx(0.7)
    assert s["recall"]["Premium"] == pytest.approx(3 / 4)
    assert s["precision"]["Premium"] == pytest.approx(3 / 4)
    assert s["confusion"].tolist() == [[3, 1, 0], [0, 2, 1], [1, 0, 2]]
    assert s["f1_macro"] == pytest.approx(f1_score(y, p, average="macro"))


def test_cost_penalizes_false_accepts():
    cm_fa = np.array([[10, 0, 0], [0, 10, 0], [1, 0, 9]])     # un Descarte aceptado como Premium
    cm_fr = np.array([[9, 0, 1], [0, 10, 0], [0, 0, 10]])     # un Premium rechazado como Descarte
    assert expected_cost(cm_fa) > expected_cost(cm_fr)


def test_ordinal_mae():
    assert ordinal_mae([0, 1, 2], [0, 1, 2]) == 0
    assert ordinal_mae([0, 0], [2, 1]) == pytest.approx(1.5)


def test_mcnemar():
    y = np.zeros(40, int)
    a = y.copy()
    b = y.copy(); b[:10] = 1          # B falla en 10 casos que A acierta
    r = mcnemar_exact(y, a, b)
    assert (r["b"], r["c"]) == (10, 0) and r["p_value"] < 0.01
    assert mcnemar_exact(y, a, a)["p_value"] == 1.0


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 300)
    p = np.where(rng.random(300) < 0.9, y, (y + 1) % 3)
    f = lambda a, b: f1_score(a, b, average="macro")
    lo, hi = bootstrap_ci(y, p, f, n_boot=300)
    assert lo <= f(y, p) <= hi and hi - lo < 0.15
