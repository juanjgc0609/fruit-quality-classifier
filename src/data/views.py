"""
Vistas de una imagen
====================
Cada vista es una forma de presentar la foto al modelo. `full` y `fruit` son
candidatas reales; `clahe` normaliza la iluminación; `border`, `background` y
`silhouette` son controles: ocultan la fruta o su color para medir cuánto se
puede predecir sin mirar lo que se quiere evaluar.
"""

from __future__ import annotations

import cv2
import numpy as np

from src.config import SEGMENT_FIX_POLARITY
from src.data.segmentation import segment_fruit

CANDIDATE_VIEWS = ("full", "fruit", "clahe")
CONTROL_VIEWS = ("border", "background", "silhouette")
GRAY = 128
BORDER_FRACTION = 0.10


def letterbox(image: np.ndarray, fill: int = GRAY) -> np.ndarray:
    """Rellena a cuadrado sin deformar."""
    h, w = image.shape[:2]
    side = max(h, w)
    out = np.full((side, side, 3), fill, np.uint8)
    y, x = (side - h) // 2, (side - w) // 2
    out[y:y + h, x:x + w] = image
    return out


def apply_view(image_rgb: np.ndarray, view: str = "full") -> np.ndarray:
    if view == "full":
        return image_rgb
    if view == "clahe":
        lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
        lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    if view == "border":
        h, w = image_rgb.shape[:2]
        my, mx = max(1, int(h * BORDER_FRACTION)), max(1, int(w * BORDER_FRACTION))
        out = image_rgb.copy()
        out[my:h - my, mx:w - mx] = GRAY
        return out

    seg = segment_fruit(image_rgb, fix_polarity=SEGMENT_FIX_POLARITY)
    inside = seg.mask > 0
    if view == "fruit":
        if seg.fallback:
            return letterbox(image_rgb)
        x, y, w, h = seg.bbox
        out = np.where(inside[..., None], image_rgb, GRAY).astype(np.uint8)
        return letterbox(out[y:y + h, x:x + w])
    if view == "background":
        return np.where(inside[..., None], GRAY, image_rgb).astype(np.uint8)
    if view == "silhouette":
        return np.repeat(np.where(inside, 255, 0).astype(np.uint8)[..., None], 3, axis=2)
    raise ValueError(f"vista desconocida: {view}")
