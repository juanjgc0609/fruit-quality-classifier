import cv2
import numpy as np
import pandas as pd

from src.app.inference import ML_NAME, analyze_many
from src.app.label import agreement, sample_to_label
from src.app.live import smooth
from src.data.preprocessing import hash_split
from src.data.segmentation import segment_fruit, segment_instances
from src.models.scale import detect_coin, diameter_from_coin


def test_sphere_correction_recovers_true_diameter():
    f, h, r, c = 3000.0, 30.0, 4.0, 2.3            # px, cm
    fruit_px = 2 * f * np.tan(np.arcsin(r / (h - r)))
    coin_px = f * c / h
    assert np.isclose(diameter_from_coin(fruit_px, coin_px, c, f), 2 * r)
    assert diameter_from_coin(fruit_px, coin_px, c) > 2 * r    # sin focal sobrestima


def test_segmented_diameter_matches_known_circle():
    for radius in (40, 70, 110):
        img = np.full((400, 400, 3), 245, np.uint8)
        cv2.circle(img, (200, 200), radius, (200, 40, 30), -1)
        measured = segment_fruit(img, fix_polarity=True).diameter_norm * np.hypot(400, 400)
        assert abs(measured - 2 * radius) / (2 * radius) < 0.05


def test_coin_detected_outside_fruit():
    img = np.full((600, 800, 3), 240, np.uint8)
    cv2.circle(img, (300, 300), 150, (180, 40, 30), -1)
    cv2.circle(img, (650, 120), 40, (90, 90, 90), -1)
    px = detect_coin(img, exclude_bbox=(150, 150, 300, 300))
    assert px is not None and abs(px - 80) < 8


def test_hash_split_is_stable_when_data_is_added():
    def table(n):
        return pd.DataFrame({"abs_path": [f"f{i}.jpg" for i in range(n)], "group_id": range(n),
                             "source": "propio", "quality": "Premium"})
    a, b = hash_split(table(200), 0.3), hash_split(table(400), 0.3)
    assert a["split"].tolist() == b["split"].tolist()[:200]
    assert set(a["split"]) == {"train", "val", "test", "external"}


def test_labeling_helpers_and_vote():
    labels = pd.DataFrame({"path": list("abcdef"), "quality": ["x", "y"] * 3, "source": "k"})
    assert len(sample_to_label(labels, 2)) == 4
    a = pd.DataFrame({"path": list("abc"), "calidad": ["Premium", "Estándar", "Descarte"]})
    n, k = agreement(a, a, "calidad", ["Premium", "Estándar", "Descarte"])
    assert n == 3 and k == 1.0
    assert smooth(["Premium", "Descarte", "Descarte"]) == "Descarte"


def test_no_coin_returns_none():
    img = np.full((600, 800, 3), 240, np.uint8)
    cv2.rectangle(img, (100, 100), (400, 400), (180, 40, 30), -1)
    assert detect_coin(img, exclude_bbox=(100, 100, 300, 300)) is None


def test_two_fruits_are_analyzed_separately():
    class Stub:
        def predict_proba(self, x):
            return np.array([[0.9, 0.05, 0.05]])

    img = np.full((400, 700, 3), 245, np.uint8)
    cv2.circle(img, (180, 200), 90, (200, 40, 30), -1)
    cv2.circle(img, (500, 200), 60, (200, 40, 30), -1)
    out = analyze_many(img, ML_NAME, Stub(), None, (0.1, 0.2))
    assert len(out) == 2 and all(r.top_class == "Premium" for _, r in out)
    assert len({round(r.diameter_norm, 2) for _, r in out}) == 2


def test_instances_on_dark_table_and_unequal_sizes():
    for background, fruit in ((245, (200, 40, 30)), (30, (220, 180, 60))):
        img = np.full((500, 800, 3), background, np.uint8)
        cv2.circle(img, (250, 250), 200, fruit, -1)
        cv2.circle(img, (650, 250), 80, fruit, -1)
        assert len(segment_instances(img)) == 2
