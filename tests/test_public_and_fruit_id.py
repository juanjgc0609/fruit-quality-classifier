from pathlib import Path

import numpy as np
import pytest

from src.data.public import parse_label, scan_public
from src.models.fruit_id import FruitRecognizer


@pytest.mark.parametrize("path,expected", [
    ("train/freshapples/a.png", ("Apple", "Premium")),
    ("test/rottenoranges/a.png", ("Orange", "Descarte")),
    ("Semi-Fresh/Banana/a.jpg", ("Banana", "Estándar")),
    ("stale_apple/a.jpg", ("Apple", "Descarte")),
    ("Lime/Bad/a.jpg", ("Lime", "Descarte")),
    ("Banana/Unripe/a.jpg", None),          # madurez, no calidad
    ("Fresh/Pineapple/a.jpg", None),
    ("Fresh/Custard Apple/a.jpg", None),
    ("freshlemon/a.jpg", None),             # limón no es lima
    ("Augmented/Fresh Apple/a.jpg", None),
    ("Apple/a.jpg", None),
])
def test_parse_label(path, expected):
    assert parse_label(Path(path)) == expected


def test_scan_public_uses_dataset_name_as_source(tmp_path):
    img = tmp_path / "public/mi_conjunto/freshbanana/a.jpg"
    img.parent.mkdir(parents=True)
    img.write_bytes(b"x")
    df = scan_public(tmp_path / "public", tmp_path)
    assert df.loc[0, ["fruit", "quality", "source"]].tolist() == ["Banana", "Premium", "mi_conjunto"]
    assert scan_public(tmp_path / "nada", tmp_path).empty


def test_unknown_class_rejects_what_a_threshold_accepts():
    rng = np.random.default_rng(0)

    def cloud(center, n=80):
        return np.asarray(center) + rng.normal(0, 0.15, (n, 3))

    known = np.concatenate([cloud([1, 0, 0]), cloud([0, 1, 0])])
    names = ["Apple"] * 80 + ["Banana"] * 80
    # Lejos de la frontera entre las dos: el umbral solo no la detecta.
    other = [2, 0, 2]
    plain = FruitRecognizer(embedder=lambda x: x).fit(known, names)
    exposed = FruitRecognizer(embedder=lambda x: x).fit(known, names, cloud(other))
    for rec in (plain, exposed):
        rec.calibrate(known)
    probe = cloud(other, 40)
    assert (plain.scores(probe)[1] < plain.threshold).mean() < 0.2
    assert (exposed.scores(probe)[1] < exposed.threshold).mean() > 0.9
    assert (exposed.scores(known)[1] >= exposed.threshold).mean() > 0.9
