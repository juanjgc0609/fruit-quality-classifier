"""Composición del recorte limpio; no necesita el segmentador."""
import cv2
import numpy as np
import pandas as pd
import pytest

from src.data.isolate import compose
from src.data.preprocessing import use_clean_images


def scene(finger: int = 0, radius: int = 120):
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (600, 800, 3), dtype=np.uint8)
    yy, xx = np.mgrid[:600, :800]
    fruit = (xx - 400) ** 2 + (yy - 300) ** 2 < radius ** 2
    hand = np.zeros_like(fruit)
    if finger:
        hand[300 - finger // 2: 300 + finger // 2, 400 - (radius if finger > 60 else -radius // 2):] = True
    return img, fruit, hand


def test_background_is_white_and_square():
    res = compose(*scene())
    assert res.ok and res.image.shape[0] == res.image.shape[1]
    assert (res.image[0, 0] == 255).all()
    assert res.occluded == 0


def test_finger_notch_is_filled_and_measured():
    res = compose(*scene(finger=30))
    assert res.ok and 0 < res.occluded < 0.2
    centre = res.image.shape[0] // 2
    notch = res.image[centre, int(res.image.shape[1] * 0.85)]
    assert not (notch == 255).all()


@pytest.mark.parametrize("kwargs,reason", [({"radius": 30}, "pocos_pixeles"),
                                           ({"finger": 70}, "tapada_por_mano")])
def test_rejections(kwargs, reason):
    assert compose(*scene(**kwargs)).reason == reason


def test_blurred_fruit_is_rejected():
    img, fruit, hand = scene()
    assert compose(cv2.GaussianBlur(img, (0, 0), 12), fruit, hand).reason == "borrosa"


def test_table_swaps_paths_and_drops_rejected(tmp_path):
    names = ["data/raw/a.jpg", "data/raw/b.jpg"]
    report = tmp_path / "report.csv"
    pd.DataFrame({"source": names, "ok": [1, 0], "reason": ["", "borrosa"],
                  "clean": ["data/clean/raw/a.jpg", ""], "diameter_norm": [0.3, 0.0]}
                 ).to_csv(report, index=False)
    df = pd.DataFrame({"path": names, "abs_path": [tmp_path / n for n in names]})
    out = use_clean_images(df, report, tmp_path)
    assert out["path"].tolist() == ["data/clean/raw/a.jpg"]
    assert out["source_diameter"].tolist() == [0.3]
    assert out["original"].tolist() == ["data/raw/a.jpg"]
