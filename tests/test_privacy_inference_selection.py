import numpy as np
import pytest
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from src.app.inference import UNSURE, analyze
from src.data.privacy import has_gps, sanitize_folder, strip_metadata
from src.models.selection import Candidate, fit_candidates, pick_best
from tests.conftest import make_fruit


def _jpeg_with_gps(path):
    im = Image.fromarray(make_fruit())
    exif = Image.Exif()
    exif.get_ifd(0x8825).update({1: "N", 2: (3.0, 26.0, 0.0), 3: "W", 4: (76.0, 31.0, 0.0)})
    im.save(path, exif=exif)


def test_strip_metadata_removes_gps(tmp_path):
    src = tmp_path / "in.jpg"
    _jpeg_with_gps(src)
    assert has_gps(src)
    out = strip_metadata(src, tmp_path / "out" / "in.jpg")
    assert not has_gps(out)
    assert Image.open(out).size == Image.open(src).size


def test_sanitize_folder_audit(tmp_path):
    (tmp_path / "raw").mkdir()
    for i in range(3):
        _jpeg_with_gps(tmp_path / "raw" / f"{i}.jpg")
    s = sanitize_folder(tmp_path / "raw", tmp_path / "clean")
    assert s == {"procesadas": 3, "con_gps_antes": 3, "con_gps_despues": 0}


class _StubML:
    def __init__(self, proba): self._p = np.array([proba])
    def predict_proba(self, X): return self._p


def test_low_confidence_returns_unsure():
    img = make_fruit()
    thr = (0.2, 0.4)
    r = analyze(img, "XGBoost (HOG + color)", _StubML([0.40, 0.35, 0.25]), None, thr, 0.6)
    assert r.quality == UNSURE and r.needs_review and r.top_class == "Premium"
    r = analyze(img, "XGBoost (HOG + color)", _StubML([0.05, 0.05, 0.90]), None, thr, 0.6)
    assert r.quality == "Descarte" and not r.needs_review and r.inference_ms > 0
    assert r.size in {"Pequeño", "Mediano", "Grande"}


def test_selection_uses_validation_not_test():
    X, y = make_classification(600, 20, n_informative=8, n_classes=3, random_state=0)
    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
    grid = {"n_estimators": [20, 60], "max_depth": [3, None]}
    g = np.arange(len(ytr)) // 3          # bloques de 3 imágenes = "ráfagas"
    cands = [Candidate("rf_a", RandomForestClassifier(random_state=0), grid, Xtr, ytr, groups=g),
             Candidate("rf_b", RandomForestClassifier(random_state=1), grid, Xtr[:150], ytr[:150], groups=g[:150])]
    fit_candidates(cands, Xva, yva, cv=3)
    best = pick_best(cands)
    assert best.val_f1 == max(c.val_f1 for c in cands)
    assert best.best_params and 0 < best.cv_f1 <= 1
