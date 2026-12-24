import numpy as np
import pytest

from src.data.segmentation import (assign_quality_by_damage, assign_size_class,
                                   compute_size_thresholds, segment_fruit)
from tests.conftest import make_fruit


def test_diameter_matches_circle():
    seg = segment_fruit(make_fruit(size=224, radius=60), fix_polarity=True)
    assert not seg.fallback
    assert seg.diameter_norm == pytest.approx(2 * 60 / np.hypot(224, 224), rel=0.10)


def test_bigger_fruit_has_bigger_diameter():
    small = segment_fruit(make_fruit(radius=30), fix_polarity=True).diameter_norm
    large = segment_fruit(make_fruit(radius=80), fix_polarity=True).diameter_norm
    assert large > 2 * small * 0.8


def test_size_is_resolution_invariant():
    a = segment_fruit(make_fruit(size=224, radius=60), fix_polarity=True).diameter_norm
    b = segment_fruit(make_fruit(size=448, radius=120), fix_polarity=True).diameter_norm
    assert a == pytest.approx(b, rel=0.08)


def test_dark_background_also_works():
    img = make_fruit(radius=60, bg=(20, 20, 20), color=(220, 60, 40))
    seg = segment_fruit(img, fix_polarity=True)
    assert not seg.fallback
    assert seg.diameter_norm == pytest.approx(2 * 60 / np.hypot(224, 224), rel=0.10)


def test_legacy_mode_falls_back_on_light_background():
    """Documenta el fallo conocido del modo por defecto (fondo claro y uniforme):
    es el comportamiento con el que se generaron los resultados reportados."""
    legacy = segment_fruit(make_fruit(radius=60))
    assert legacy.fallback and legacy.area_ratio == 1.0


def test_terciles_and_assignment():
    d = np.linspace(0.1, 0.6, 300)
    q33, q66 = compute_size_thresholds(d)
    assert q33 < q66
    assert assign_size_class(0.0, (q33, q66)) == "Pequeño"
    assert assign_size_class((q33 + q66) / 2, (q33, q66)) == "Mediano"
    assert assign_size_class(1.0, (q33, q66)) == "Grande"
    labels = [assign_size_class(x, (q33, q66)) for x in d]
    # por construcción los terciles reparten ~1/3 en cada clase
    assert all(abs(labels.count(c) / len(d) - 1 / 3) < 0.02 for c in set(labels))


@pytest.mark.parametrize("dmg,cls", [(0.5, "Premium"), (10, "Estándar"), (40, "Descarte")])
def test_damage_mapping(dmg, cls):
    assert assign_quality_by_damage(dmg) == cls
