import numpy as np
import pytest

from src.models import calibration as cal
from src.models.metrics import bootstrap_ci, paired_bootstrap_diff
from src.models.profiling import energy_kwh, latency_ms


def _perfectly_calibrated(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    conf = rng.uniform(0.4, 0.99, n)
    y = np.zeros(n, dtype=int)
    proba = np.zeros((n, 3))
    for i, c in enumerate(conf):
        right = rng.random() < c
        pred = 0 if right else 1
        proba[i] = [(1 - c) / 2] * 3
        proba[i, pred] = c
        y[i] = 0
    return y, proba


def test_ece_small_when_calibrated_and_large_when_overconfident():
    y, p = _perfectly_calibrated()
    assert cal.ece(y, p) < 0.03
    over = np.full((1000, 3), 0.0)
    over[:, 0] = 0.99
    over[:, 1:] = 0.005
    y_bad = np.where(np.arange(1000) % 2 == 0, 0, 1)      # solo 50 % acierta
    assert cal.ece(y_bad, over) > 0.4


def test_brier_bounds():
    y = np.array([0, 1])
    assert cal.brier(y, np.eye(3)[[0, 1]]) == 0.0
    assert cal.brier(y, np.eye(3)[[1, 0]]) == pytest.approx(2.0)


def test_risk_coverage_monotone_and_threshold():
    y, p = _perfectly_calibrated()
    rc = cal.risk_coverage(y, p)
    assert all(a >= b - 1e-12 for a, b in zip(rc["coverage"], rc["coverage"][1:]))
    t = cal.pick_threshold(y, p, max_risk=0.10)
    conf = p.max(1)
    kept = conf >= t
    assert (p.argmax(1)[kept] != y[kept]).mean() <= 0.10 + 1e-9


def test_temperature_scaling_flattens_overconfident_logits():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 3, 2000)
    z = rng.normal(size=(2000, 3))
    z[np.arange(2000), y] += 1.0            # señal moderada
    z *= 5.0                                # sobreconfianza artificial
    assert cal.temperature_scale(z, y) > 2.0


def test_group_bootstrap_wider_than_image_bootstrap_with_bursts():
    rng = np.random.default_rng(0)
    n_groups, burst = 80, 10
    g = np.repeat(np.arange(n_groups), burst)
    group_ok = rng.random(n_groups) < 0.8                # cada ráfaga acierta o falla junta
    y = np.zeros(len(g), dtype=int)
    pred = np.where(group_ok[g], 0, 1)
    acc = lambda a, b: float(np.mean(a == b))
    lo_i, hi_i = bootstrap_ci(y, pred, acc, n_boot=500)
    lo_g, hi_g = bootstrap_ci(y, pred, acc, n_boot=500, groups=g)
    assert (hi_g - lo_g) > 1.5 * (hi_i - lo_i)


def test_paired_bootstrap_detects_real_difference():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 3, 600)
    a = y.copy()
    b = y.copy()
    flip = rng.random(600) < 0.25
    b[flip] = (b[flip] + 1) % 3
    acc = lambda t, p: float(np.mean(t == p))
    r = paired_bootstrap_diff(y, a, b, acc, n_boot=400)
    assert r["significant"] and r["diff"] > 0.15


def test_latency_and_energy():
    r = latency_ms(lambda x: sum(range(x)), [(1000,)] * 5, warmup=1)
    assert r["median_ms"] >= 0 and r["n"] == 5
    lo, hi = energy_kwh(3600.0, (50.0, 100.0))
    assert lo == pytest.approx(0.05) and hi == pytest.approx(0.1)


def test_apply_temperature_keeps_argmax_and_softens():
    from src.app.inference import apply_temperature
    p = np.array([0.8, 0.15, 0.05])
    soft = apply_temperature(p, 2.0)
    assert soft.argmax() == 0 and soft[0] < 0.8 and soft.sum() == pytest.approx(1.0)
    assert apply_temperature(p, 1.0) == pytest.approx(p)


@pytest.mark.parametrize("value", [0, 255, 128])
def test_uniform_image_is_never_classified(value):
    from src.app.inference import ML_NAME, UNSURE, analyze

    class Sure:
        def predict_proba(self, x):
            return np.array([[1.0, 0.0, 0.0]])

    img = np.full((240, 320, 3), value, np.uint8)
    r = analyze(img, ML_NAME, Sure(), None, (0.25, 0.37))
    assert r.quality == UNSURE and r.no_fruit and r.needs_review
