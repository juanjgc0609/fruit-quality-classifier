"""
Descriptores interpretables calculados dentro de la máscara de la fruta
======================================================================
Color (HSV y Lab: media, desviación y tercer momento; tono como ángulo), manchas
(fracciones de píxeles oscuros y pardos, absolutas y relativas a la propia
fruta), textura (LBP uniforme y GLCM) y forma. Al usar solo la región de la
fruta, el fondo no puede influir en el color ni en las manchas.
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

from src.config import FEATURE_IMG_SIZE, SEGMENT_FIX_POLARITY
from src.data.segmentation import segment_fruit

_HUE_BINS = 16
_GLCM_LEVELS = 16
_GLCM_PROPS = ("contrast", "homogeneity", "energy", "correlation")

# Número de columnas por familia, en el orden en que se concatenan.
FAMILIES: dict[str, int] = {
    "color": 9 + 9 + 2 + _HUE_BINS,
    "manchas": 4,
    "textura": 10 + len(_GLCM_PROPS) + 2,
    "forma": 5,
}


def family_slices() -> dict[str, np.ndarray]:
    out, start = {}, 0
    for name, size in FAMILIES.items():
        out[name] = np.arange(start, start + size)
        start += size
    return out


def _moments(pixels: np.ndarray) -> np.ndarray:
    p = pixels.astype(np.float64) / 255.0
    # Raíz cúbica del tercer momento central: estable en regiones casi uniformes.
    third = np.cbrt(((p - p.mean(0)) ** 3).mean(0))
    return np.concatenate([p.mean(0), p.std(0), third])


def extract_handcrafted(image_rgb: np.ndarray) -> np.ndarray:
    img = cv2.resize(image_rgb, FEATURE_IMG_SIZE)
    seg = segment_fruit(img, fix_polarity=SEGMENT_FIX_POLARITY)
    mask = seg.mask > 0
    if mask.sum() < 50:
        mask = np.ones(img.shape[:2], bool)

    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    h, s, v = (hsv[..., i][mask].astype(np.float64) for i in range(3))

    angle = h * (2 * np.pi / 180.0)
    hue_hist = np.histogram(h, bins=_HUE_BINS, range=(0, 180))[0] / len(h)
    color = np.concatenate([_moments(hsv[mask]), _moments(lab[mask]),
                            [np.sin(angle).mean(), np.cos(angle).mean()], hue_hist])

    median_v = np.median(v)
    spots = np.array([
        (v < 60).mean(),                                   # oscuros
        ((h >= 5) & (h <= 25) & (s > 60) & (v < 160)).mean(),   # pardos
        (v < 0.6 * median_v).mean(),                       # mucho más oscuros que la fruta
        (v < 0.8 * median_v).mean(),
    ])

    lbp = local_binary_pattern(gray, 8, 1, method="uniform")[mask]
    lbp_hist = np.histogram(lbp, bins=10, range=(0, 10))[0] / len(lbp)
    # Nivel 0 reservado para el fondo, que se descarta de la matriz de coocurrencia.
    q = np.where(mask, 1 + (gray.astype(int) * (_GLCM_LEVELS - 1)) // 256, 0).astype(np.uint8)
    glcm = graycomatrix(q, distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=_GLCM_LEVELS, symmetric=True)[1:, 1:]
    props = [float(np.nan_to_num(graycoprops(glcm, p)).mean()) for p in _GLCM_PROPS]
    lap = cv2.Laplacian(gray, cv2.CV_64F)[mask]
    edges = cv2.Canny(gray, 60, 150)[mask]
    texture = np.concatenate([lbp_hist, props, [np.log1p(lap.var()), (edges > 0).mean()]])

    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    area, per = cv2.contourArea(c), cv2.arcLength(c, True)
    hull = cv2.contourArea(cv2.convexHull(c))
    (_, (rw, rh), _) = cv2.minAreaRect(c)
    shape = np.array([
        4 * np.pi * area / (per ** 2 + 1e-9),
        area / (hull + 1e-9),
        max(rw, rh) / (min(rw, rh) + 1e-9),
        area / (rw * rh + 1e-9),
        seg.area_ratio,
    ])
    return np.concatenate([color, spots, texture, shape]).astype(np.float32)
