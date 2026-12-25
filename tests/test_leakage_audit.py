import cv2
import numpy as np
import pandas as pd

from src.data.audit import audit, capture_time
from src.data.dedup import assign_groups
from src.data.preprocessing import grouped_split, size_thresholds_by_fruit
from tests.conftest import make_fruit
from tests.test_data_pipeline import _textured


def test_rotated_and_flipped_copies_share_group(write_img):
    base = _textured(0)
    paths = [write_img("a.png", base),
             write_img("b.png", np.ascontiguousarray(np.rot90(base))),
             write_img("c.png", np.ascontiguousarray(base[:, ::-1])),
             write_img("d.png", _textured(5))]
    g = assign_groups(paths)
    assert g[0] == g[1] == g[2] != g[3]


def test_time_burst_joins_only_same_folder_and_close_in_time(write_img):
    base = _textured(2)
    moved = np.ascontiguousarray(np.roll(base, 8, axis=1))
    paths = [write_img("a.png", base), write_img("b.png", moved)]
    alone = assign_groups(paths, rotated_thr=None)
    assert alone[0] != alone[1]
    near = assign_groups(paths, rotated_thr=None, times=[100.0, 101.0], folders=["x", "x"])
    assert near[0] == near[1]
    for times, folders in (([100.0, 160.0], ["x", "x"]), ([100.0, 101.0], ["x", "y"])):
        g = assign_groups(paths, rotated_thr=None, times=times, folders=folders)
        assert g[0] != g[1]


def test_capture_time_from_filename(write_img):
    a = write_img("IMG_20260101_120000.png", _textured(0))
    b = write_img("IMG_20260101_120002.png", _textured(1))
    assert capture_time(b) - capture_time(a) == 2


def test_audit_removes_duplicates_conflicts_and_unusable(write_img, tmp_path):
    a, b = _textured(0), _textured(1)
    rows = [(write_img("a.png", a), "Premium"), (write_img("a2.png", a), "Premium"),
            (write_img("b.png", b), "Premium"), (write_img("b2.png", b), "Descarte"),
            (write_img("gris.png", np.repeat(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)[..., None], 3, 2)), "Premium"),
            (write_img("negra.png", np.zeros((100, 100, 3), np.uint8)), "Premium")]
    broken = tmp_path / "rota.jpg"
    broken.write_bytes(b"x")
    rows.append((broken, "Premium"))
    kept, dropped = audit(pd.DataFrame(rows, columns=["abs_path", "quality"]))
    assert [p.name for p in kept["abs_path"]] == ["a.png"]
    assert sorted(dropped["motivo"]) == ["copia_exacta", "etiqueta_contradictoria",
                                         "etiqueta_contradictoria", "ilegible", "muy_oscura", "sin_color"]


def test_external_split_holds_only_own_groups():
    rng = np.random.default_rng(0)
    g = rng.integers(0, 300, 900)
    df = pd.DataFrame({"group_id": g,
                       "quality": np.array(["Premium", "Estándar", "Descarte"])[g % 3],
                       "source": np.where(g < 150, "propio", "kaggle")})
    out = grouped_split(df, external_ratio=0.3)
    ext = out[out["split"] == "external"]
    assert len(ext) and (ext["source"] == "propio").all()
    assert (out.groupby("group_id")["split"].nunique() == 1).all()


def test_size_thresholds_differ_by_fruit():
    df = pd.DataFrame({"split": "train", "fruit": ["a"] * 90 + ["b"] * 90,
                       "diameter_norm": np.r_[np.linspace(.1, .2, 90), np.linspace(.5, .6, 90)]})
    t = size_thresholds_by_fruit(df)
    assert t["a"][1] < t["b"][0]


def test_noisy_shots_on_plain_background_group_but_other_fruit_does_not(write_img):
    rng = np.random.default_rng(0)
    base = make_fruit(radius=50)
    noisy = np.clip(base + rng.normal(0, 2, base.shape), 0, 255).astype(np.uint8)
    paths = [write_img("a.png", base), write_img("b.png", noisy),
             write_img("c.png", make_fruit(radius=50, color=(230, 210, 60)))]
    g = assign_groups(paths)
    assert g[0] == g[1] != g[2]
