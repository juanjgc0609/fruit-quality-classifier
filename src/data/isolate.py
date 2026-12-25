"""
Aislamiento de la fruta antes de entrenar y de predecir
=======================================================
Un segmentador preentrenado con vocabulario abierto (YOLOE) localiza la fruta y la
mano. Se conserva solo la fruta, sobre fondo blanco y recortada, para que ni la mano
ni el fondo sirvan de pista de la calidad. Solo interviene en el preprocesamiento:
los clasificadores del proyecto se siguen entrenando desde cero.

Se descarta la imagen si no hay fruta, si la mano tapa demasiado, si la fruta ocupa
muy pocos píxeles o si el recorte está borroso.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.config import PROJECT_ROOT

SEGMENTER_DIR = PROJECT_ROOT / "models" / "segmenter"

PROMPTS = ["apple", "banana", "guava", "lime", "orange", "pomegranate",
           "fruit", "rotten fruit", "hand"]
WEIGHTS = "yoloe-11l-seg.pt"
MIN_CONFIDENCE = 0.15
MIN_FRUIT_SIDE = 64      # px del lado mayor de la fruta en la foto original
MAX_OCCLUDED = 0.20      # fracción de la fruta tapada por la mano
MIN_SHARPNESS = 12.0     # varianza del laplaciano dentro de la fruta, a 224 px
OUT_MAX_SIDE = 512
MARGIN = 0.08


@dataclass
class Isolated:
    ok: bool
    reason: str = ""                 # motivo del descarte
    image: np.ndarray | None = None  # fruta sobre blanco, mismo orden de canales que la entrada
    confidence: float = 0.0
    occluded: float = 0.0
    sharpness: float = 0.0
    fruit_px: int = 0
    diameter_norm: float = 0.0       # respecto a la diagonal de la foto original
    bbox: tuple = (0, 0, 0, 0)


def _main_parts(mask: np.ndarray, keep: float = 0.15) -> np.ndarray:
    """Componente mayor y las comparables: un dedo puede partir la fruta en dos."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if n <= 1:
        return mask
    area = stats[:, cv2.CC_STAT_AREA].copy()
    area[0] = 0
    return np.isin(labels, np.flatnonzero(area >= keep * area.max()))


def compose(image: np.ndarray, fruit: np.ndarray, hand: np.ndarray,
            confidence: float = 1.0) -> Isolated:
    """Recorte limpio a partir de las máscaras booleanas de una fruta y de la mano."""
    fruit = _main_parts(fruit & ~hand)
    if fruit.sum() < 50:
        return Isolated(False, "sin_fruta", confidence=confidence)

    # La muesca que deja un dedo: huecos del cierre morfológico que coinciden con la mano.
    x, y, w, h = cv2.boundingRect(fruit.astype(np.uint8))
    pad = int(0.25 * max(w, h)) + 2
    x0, y0 = max(x - pad, 0), max(y - pad, 0)
    x1, y1 = min(x + w + pad, fruit.shape[1]), min(y + h + pad, fruit.shape[0])
    img, f, hd = image[y0:y1, x0:x1], fruit[y0:y1, x0:x1], hand[y0:y1, x0:x1]
    scale = min(1.0, 256 / max(f.shape))
    small = cv2.resize(f.astype(np.uint8), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    # Núcleo del grosor de la fruta: cierra dedos sin rellenar la curva de un banano.
    k = max(3, int(2 * cv2.distanceTransform(small, cv2.DIST_L2, 5).max()) | 1)
    closed = cv2.morphologyEx(cv2.copyMakeBorder(small, k, k, k, k, cv2.BORDER_CONSTANT),
                              cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))[k:-k, k:-k]
    closed = cv2.resize(closed, (f.shape[1], f.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    contours, _ = cv2.findContours(f.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = np.zeros(f.shape, np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(np.concatenate(contours)), 1)
    if f.sum() > 0.85 * hull.sum():       # fruta redondeada: su contorno sin dedos es convexo
        closed |= hull > 0
    filled = np.zeros(f.shape, np.uint8)
    cv2.drawContours(filled, contours, -1, 1, cv2.FILLED)
    f = f | ((filled > 0) & ~hd)          # hueco interior (pedúnculo, brillo) que no es la mano
    near_hand = cv2.dilate(hd.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    notch = closed & near_hand & ~f
    occluded = float(notch.sum() / (f.sum() + notch.sum()))

    full = f | notch
    side_px = int(max(w, h))
    diameter = 2.0 * np.sqrt(full.sum() / np.pi) / np.hypot(*image.shape[:2])
    info = dict(confidence=confidence, occluded=occluded, fruit_px=side_px,
                diameter_norm=float(diameter), bbox=(int(x), int(y), int(w), int(h)))
    if occluded > MAX_OCCLUDED:
        return Isolated(False, "tapada_por_mano", **info)
    if side_px < MIN_FRUIT_SIDE:
        return Isolated(False, "pocos_pixeles", **info)

    if notch.any():      # relleno estimado; queda registrado en `occluded`
        hole = cv2.dilate(notch.astype(np.uint8), np.ones((3, 3), np.uint8))
        source = img.copy()
        source[~full] = np.median(img[f], axis=0)     # que la mano no tiña el relleno
        img = cv2.inpaint(source, hole, 5, cv2.INPAINT_TELEA)

    ys, xs = np.where(full)
    crop = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy()
    m = full[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    crop[~m] = 255
    side = int(round(max(crop.shape[:2]) * (1 + 2 * MARGIN)))
    canvas = np.full((side, side, 3), 255, np.uint8)
    oy, ox = (side - crop.shape[0]) // 2, (side - crop.shape[1]) // 2
    canvas[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
    if side > OUT_MAX_SIDE:
        canvas = cv2.resize(canvas, (OUT_MAX_SIDE, OUT_MAX_SIDE), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(cv2.resize(canvas, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    inner = cv2.erode((gray < 250).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F)[inner].var()) if inner.sum() > 100 else 0.0
    if sharp < MIN_SHARPNESS:
        return Isolated(False, "borrosa", sharpness=sharp, **info)
    return Isolated(True, image=canvas, sharpness=sharp, **info)


class FruitIsolator:
    """Envuelve el segmentador. Requiere `requirements-clean.txt`."""

    def __init__(self, weights: str = WEIGHTS, folder: Path = SEGMENTER_DIR):
        import torch
        from ultralytics import YOLOE

        folder.mkdir(parents=True, exist_ok=True)
        self.model = YOLOE(str(folder / weights))        # se descarga la primera vez
        key = hashlib.sha256("|".join([weights, *PROMPTS]).encode()).hexdigest()[:12]
        cache = folder / f"prompts_{key}.pt"
        if cache.exists():
            embedding = torch.load(cache, map_location="cpu")
        else:                                            # el codificador de texto solo hace falta una vez
            here = os.getcwd()
            os.chdir(folder)
            try:
                embedding = self.model.get_text_pe(PROMPTS)
            finally:
                os.chdir(here)
            torch.save(embedding.cpu(), cache)
        self.model.set_classes(PROMPTS, embedding)

    def masks(self, bgr: np.ndarray):
        """(frutas [(confianza, máscara)], máscara de la mano)."""
        r = self.model.predict(bgr, conf=MIN_CONFIDENCE, imgsz=640, verbose=False,
                               retina_masks=True)[0]
        hand = np.zeros(bgr.shape[:2], bool)
        fruits = []
        if r.masks is not None:
            for mask, cls, conf in zip(r.masks.data.cpu().numpy() > 0.5,
                                       r.boxes.cls.int().tolist(), r.boxes.conf.tolist()):
                if PROMPTS[cls] == "hand":
                    hand |= mask
                else:
                    fruits.append((float(conf), mask))
        return fruits, hand

    def __call__(self, bgr: np.ndarray) -> Isolated:
        """La fruta principal de la foto."""
        fruits, hand = self.masks(bgr)
        if not fruits:
            return Isolated(False, "sin_fruta")
        conf, mask = max(fruits, key=lambda cm: cm[0] * np.sqrt(cm[1].sum()))
        return compose(bgr, mask, hand, conf)

    def instances(self, bgr: np.ndarray) -> list[Isolated]:
        """Todas las frutas de la foto, sin repetir la misma con dos etiquetas."""
        fruits, hand = self.masks(bgr)
        kept, out = [], []
        for conf, mask in sorted(fruits, key=lambda cm: -cm[0]):
            if any((mask & other).sum() > 0.5 * min(mask.sum(), other.sum()) for other in kept):
                continue
            kept.append(mask)
            out.append(compose(bgr, mask, hand, conf))
        return out
