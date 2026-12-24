import numpy as np

from src.features.extract import _COLOR_BINS, extract_features
from tests.conftest import make_fruit


def test_feature_vector_shape_and_color_histograms():
    v = extract_features(make_fruit())
    # HOG 128x128, celdas de 16 px, bloques 2x2: 7*7 bloques * 2*2 celdas * 9 orientaciones
    assert v.shape == (7 * 7 * 4 * 9 + 3 * _COLOR_BINS,)
    color = v[-3 * _COLOR_BINS:].reshape(3, _COLOR_BINS)
    assert np.allclose(color.sum(axis=1), 1.0, atol=1e-4)
    assert v.dtype == np.float32


def test_features_are_deterministic():
    img = make_fruit()
    assert np.array_equal(extract_features(img), extract_features(img.copy()))
