import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def make_fruit(size=224, radius=60, color=(200, 40, 40), center=None, bg=(235, 235, 235)):
    """Imagen sintética: círculo de color saturado sobre fondo claro y neutro."""
    img = np.full((size, size, 3), bg, np.uint8)
    c = center or (size // 2, size // 2)
    cv2.circle(img, c, radius, color, -1)
    return img


@pytest.fixture
def fruit_image():
    return make_fruit()


@pytest.fixture
def write_img(tmp_path):
    def _w(name, img):
        p = tmp_path / name
        cv2.imwrite(str(p), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        return p
    return _w
