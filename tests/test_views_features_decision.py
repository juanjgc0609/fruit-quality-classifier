import numpy as np
import pytest

from src.app.inference import UNSURE, analyze
from src.data.views import CANDIDATE_VIEWS, CONTROL_VIEWS, apply_view
from src.features.extract import FEATURE_KINDS, extract_features
from src.features.handcrafted import FAMILIES, family_slices
from src.models import metrics as M
from src.models.freeze import record_test_opening
from src.models.scale import fit_factor, leave_one_object_out
from tests.conftest import make_fruit


@pytest.mark.parametrize("view", CANDIDATE_VIEWS + CONTROL_VIEWS)
def test_views_return_rgb_images(view):
    out = apply_view(make_fruit(), view)
    assert out.dtype == np.uint8 and out.ndim == 3 and out.shape[2] == 3


def test_background_control_hides_fruit_color():
    out = apply_view(make_fruit(color=(200, 40, 40)), "background")
    assert tuple(out[112, 112]) == (128, 128, 128)


def test_feature_kinds_and_families():
    img = make_fruit()
    sizes = {k: extract_features(img, k).shape[0] for k in FEATURE_KINDS}
    assert sizes["combined"] == sizes["hog_hsv"] + sizes["handcrafted"]
    assert sizes["handcrafted"] == sum(FAMILIES.values()) == sum(map(len, family_slices().values()))
    assert np.isfinite(extract_features(img, "combined", "fruit")).all()


def test_handcrafted_color_ignores_background():
    cols = family_slices()["color"]
    a = extract_features(make_fruit(bg=(235, 235, 235)), "handcrafted")[cols]
    b = extract_features(make_fruit(bg=(205, 205, 205)), "handcrafted")[cols]
    assert np.abs(a - b).max() < 0.05


def test_decision_and_intervals():
    assert M.min_cost_decision(np.array([[0.6, 0.0, 0.4]]))[0] != 0
    lo, hi = M.wilson_interval(0, 100)
    assert lo == 0 and 0 < hi < 0.05
    assert M.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


class _Stub:
    classes_ = np.array(["Apple", "Banana"])

    def __init__(self, p):
        self.p = np.array([p])

    def predict_proba(self, X):
        return self.p


class _StubCNN:
    def predict(self, x, verbose=0):
        return np.array([[0.05, 0.05, 0.9]])


def test_unknown_fruit_and_disagreement_ask_for_review():
    img, ml = make_fruit(), _Stub([0.9, 0.05, 0.05])
    r = analyze(img, "ml", ml, None, (0.2, 0.4), 0.6, fruit_model=_Stub([0.5, 0.5]), fruit_threshold=0.8)
    assert r.fruit_unknown and r.quality == UNSURE
    r = analyze(img, "ml", ml, _StubCNN(), (0.2, 0.4), 0.6, compare=True)
    assert r.disagreement and r.quality == UNSURE


def test_thresholds_by_fruit_and_centimeters():
    img, ml = make_fruit(), _Stub([0.9, 0.05, 0.05])
    by_fruit = {"Apple": [0.9, 0.95]}
    r = analyze(img, "ml", ml, None, (0.0, 0.01), 0.6, fruit="Apple",
                thresholds_by_fruit=by_fruit, cm_factor=20.0)
    assert r.size == "Pequeño" and r.diameter_cm == pytest.approx(20 * r.diameter_norm)
    d = np.array([0.2, 0.3, 0.4, 0.5])
    assert fit_factor(d, 20 * d) == pytest.approx(20)
    assert leave_one_object_out(d, 20 * d, [0, 0, 1, 1])["mae_cm"] == pytest.approx(0)


def test_reused_test_set_is_recorded(tmp_path):
    data, model = tmp_path / "test.csv", tmp_path / "m.pkl"
    data.write_text("a")
    model.write_text("v1")
    assert record_test_opening(tmp_path / "log.json", [data], [model]) == 1
    assert record_test_opening(tmp_path / "log.json", [data], [model]) == 1
    model.write_text("v2")
    assert record_test_opening(tmp_path / "log.json", [data], [model]) == 2
