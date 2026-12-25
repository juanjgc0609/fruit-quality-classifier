import numpy as np

from src.models.ordinal import MIN_GAP, cumulative_probabilities, is_unimodal, unimodal_projection
from src.models.selective import certified_threshold, upper_bound, workload

SCORES = np.linspace(-12, 12, 2001)


def test_cumulative_model_is_always_unimodal():
    for gap in (0.0, MIN_GAP, 5.0):
        p = cumulative_probabilities(SCORES, -1.0, gap)
        assert np.allclose(p.sum(1), 1) and is_unimodal(p).all()


def test_gap_bound_is_tight():
    g = 0.9 * MIN_GAP
    s = 1 / (1 + np.exp(g / 2))
    assert not is_unimodal([[s, 1 - 2 * s, s]]).all()


def test_projection_keeps_decision_and_mass():
    p = np.random.default_rng(0).dirichlet([0.5] * 3, 5000)
    q = unimodal_projection(p)
    assert is_unimodal(q).all()
    assert (p.argmax(1) == q.argmax(1)).all()
    assert np.allclose(q.sum(1), 1)
    assert np.allclose(unimodal_projection([0.6, 0.1, 0.3]), [0.6, 0.2, 0.2])


def test_certified_threshold_controls_error():
    rng = np.random.default_rng(1)
    failures = 0
    for _ in range(200):
        conf = rng.uniform(0.34, 1, 1500)
        wrong = rng.uniform(size=1500) > conf          # calibrada: error = 1 − confianza
        t = certified_threshold(conf, wrong, alpha=0.10)
        if t is not None:
            failures += (1 - (1 + t) / 2) > 0.10       # error real sobre [t, 1]
    assert failures <= 20                              # δ = 5 %, con holgura


def test_too_few_cases_gives_no_guarantee():
    assert certified_threshold(np.ones(20), np.zeros(20, bool), alpha=0.05) is None
    assert upper_bound(0, 59) <= 0.05 < upper_bound(0, 57)
    assert workload(np.ones(20), np.zeros(20, bool), None)["automatico"] == 0


def test_repeated_shots_count_once():
    groups = np.repeat(np.arange(10), 50)
    assert certified_threshold(np.ones(500), np.zeros(500, bool), groups=groups) is None
