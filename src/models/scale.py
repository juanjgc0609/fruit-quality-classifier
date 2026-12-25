"""
Tamaño en centímetros a partir de una medida de referencia
=========================================================
Con la cámara a una distancia fija, el diámetro en cm es proporcional al
diámetro normalizado: d_cm = k * d_norm. `k` se estima con frutas medidas con
regla (mediana de los cocientes) y solo vale para esa distancia y ese encuadre.
"""

from __future__ import annotations

import cv2
import numpy as np


def fit_factor(diameter_norm, cm) -> float:
    d, c = np.asarray(diameter_norm, float), np.asarray(cm, float)
    ok = np.isfinite(d) & np.isfinite(c) & (d > 0)
    return float(np.median(c[ok] / d[ok]))


def leave_one_object_out(diameter_norm, cm, objects) -> dict:
    """Error al predecir cada fruta con un factor estimado sin sus propias fotos."""
    d, c, obj = np.asarray(diameter_norm, float), np.asarray(cm, float), np.asarray(objects)
    err = []
    for o in np.unique(obj):
        test = obj == o
        if test.all():
            continue
        err.extend(fit_factor(d[~test], c[~test]) * d[test] - c[test])
    err = np.asarray(err)
    return {"n": int(len(err)), "objects": int(len(np.unique(obj))),
            "mae_cm": float(np.abs(err).mean()) if len(err) else float("nan"),
            "bias_cm": float(err.mean()) if len(err) else float("nan")}


# --- Referencia en la propia foto: una moneda junto a la fruta -----------------

_FILM_DIAGONAL_MM = 43.27     # diagonal del formato 35 mm


def focal_px(focal_35mm: float, height: int, width: int) -> float:
    """Focal en píxeles a partir de la focal equivalente en 35 mm (EXIF)."""
    return float(focal_35mm * np.hypot(height, width) / _FILM_DIAGONAL_MM)


def diameter_from_coin(fruit_px: float, coin_px: float, coin_cm: float,
                       f_px: float | None = None) -> float:
    """Diámetro en cm con cámara cenital, fruta y moneda sobre la misma mesa.

    Sin focal se usa la proporción de píxeles, que sobrestima porque la fruta está
    más cerca de la cámara que la mesa. Con focal se corrige suponiendo una esfera
    centrada en el eje óptico: la distancia a la mesa es H = f·c/c_px, el semiángulo
    θ cumple tan θ = s = d_px/(2f) y sin θ = R/(H − R), de donde
    R = H·s·(√(1+s²) − s).
    """
    naive = coin_cm * fruit_px / coin_px
    if f_px is None:
        return float(naive)
    h = f_px * coin_cm / coin_px
    s = fruit_px / (2.0 * f_px)
    return float(2.0 * h * s * (np.sqrt(1.0 + s * s) - s))


def detect_coin(image_rgb: np.ndarray, exclude_bbox=None) -> float | None:
    """Diámetro en píxeles del círculo más claro (Hough) fuera de la fruta, o None."""
    gray = cv2.medianBlur(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY), 5)
    side = min(gray.shape)
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=side // 8,
                               param1=100, param2=20, minRadius=max(8, side // 50),
                               maxRadius=side // 6)
    if circles is None:
        return None
    for x, y, r in circles[0]:          # ordenados por votos
        if exclude_bbox is not None:
            bx, by, bw, bh = exclude_bbox
            if bx <= x <= bx + bw and by <= y <= by + bh:
                continue
        return float(2.0 * r)
    return None
