import cv2
import numpy as np
import pandas as pd

from src.data.dedup import assign_groups
from src.data.paths import resolve_path
from src.data.preprocessing import grouped_split
from src.config import PROJECT_ROOT
from tests.conftest import make_fruit


def test_resolve_windows_path():
    p = resolve_path("..\\..\\data\\external\\Good Quality_Fruits\\Apple_Good\\a.jpg")
    assert p == (PROJECT_ROOT / "data/external/Good Quality_Fruits/Apple_Good/a.jpg").resolve()


def _textured(seed, size=160):
    """Imagen con estructura (degradado + manchas), como una foto real."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    img = np.ascontiguousarray(np.stack([xx * 255 // size, yy * 255 // size, (xx + yy) * 255 // (2 * size)], -1).astype(np.uint8))
    for _ in range(12):
        c = tuple(int(v) for v in rng.integers(10, size - 10, 2))
        cv2.circle(img, c, int(rng.integers(5, 25)), tuple(int(v) for v in rng.integers(0, 255, 3)), -1)
    return np.ascontiguousarray(img.astype(np.uint8))


def test_near_duplicates_share_group(write_img):
    base = _textured(0)
    burst = np.clip(base.astype(int) + 6, 0, 255).astype(np.uint8)      # misma escena, otra exposición
    other = _textured(1)
    paths = [write_img("a.png", base), write_img("b.png", burst), write_img("c.png", other)]
    g = assign_groups(paths)
    assert g[0] == g[1] and g[0] != g[2]


def test_grouped_split_has_no_leakage():
    rng = np.random.default_rng(1)
    n = 900
    df = pd.DataFrame({
        "group_id": rng.integers(0, 400, n),
        "quality": rng.choice(["Premium", "Estándar", "Descarte"], n),
    })
    out = grouped_split(df)
    assert out["split"].notna().all()
    assert (out.groupby("group_id")["split"].nunique() == 1).all()
    assert set(out["split"]) == {"train", "val", "test"}
