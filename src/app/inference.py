"""
Inferencia de FruitVision (sin dependencias de Streamlit)
=========================================================
Separa la lógica de predicción de la interfaz para poder probarla de forma
automática y reutilizarla desde un script o notebook.

Flujo:  imagen RGB -> segmentación (tamaño y bbox) -> modelo de calidad ->
        si la confianza es menor que el umbral, se devuelve "No seguro".
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from src.config import CNN_IMG_SIZE, LOW_CONFIDENCE_THRESHOLD, QUALITY_CLASSES
from src.data.segmentation import assign_size_class, segment_fruit
from src.features.extract import extract_features

UNSURE = "No seguro"
CNN_NAME = "CNN (desde cero)"
ML_NAME = "XGBoost (HOG + color)"


@dataclass
class Analysis:
    quality: str               # clase de calidad o UNSURE
    top_class: str             # clase más probable (aunque la confianza sea baja)
    confidence: float          # probabilidad máxima
    proba: np.ndarray          # probabilidades por clase
    size: str                  # Pequeño / Mediano / Grande (fracción del encuadre)
    diameter_norm: float
    bbox: tuple[int, int, int, int]
    inference_ms: float        # tiempo total de análisis
    needs_review: bool         # True si la confianza < umbral


def predict_quality(image_rgb: np.ndarray, model_name: str, ml, cnn):
    """Devuelve (índice_clase, confianza, vector_de_probabilidades)."""
    if model_name == CNN_NAME and cnn is not None:
        x = (cv2.resize(image_rgb, CNN_IMG_SIZE).astype("float32") / 255.0)[None]
        proba = np.asarray(cnn.predict(x, verbose=0)[0])
    else:
        proba = np.asarray(ml.predict_proba(extract_features(image_rgb).reshape(1, -1))[0])
    idx = int(np.argmax(proba))
    return idx, float(proba[idx]), proba


def analyze(image_rgb: np.ndarray, model_name: str, ml, cnn, thresholds,
            min_confidence: float = LOW_CONFIDENCE_THRESHOLD) -> Analysis:
    """Pipeline completo de una imagen. Mide el tiempo de inferencia."""
    t0 = time.perf_counter()
    seg = segment_fruit(image_rgb)
    size_class = assign_size_class(seg.diameter_norm, thresholds)
    idx, conf, proba = predict_quality(image_rgb, model_name, ml, cnn)
    ms = (time.perf_counter() - t0) * 1000.0
    review = conf < min_confidence
    top = QUALITY_CLASSES[idx]
    return Analysis(quality=UNSURE if review else top, top_class=top, confidence=conf,
                    proba=proba, size=size_class, diameter_norm=seg.diameter_norm,
                    bbox=seg.bbox, inference_ms=ms, needs_review=review)


def draw_bbox(image_rgb: np.ndarray, bbox) -> np.ndarray:
    vis = image_rgb.copy()
    x, y, w, h = bbox
    cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 200, 0), max(2, image_rgb.shape[1] // 200))
    return vis
