"""
Inferencia de FruitVision (sin dependencias de Streamlit)
=========================================================
Separa la lógica de predicción de la interfaz para poder probarla de forma
automática y reutilizarla desde un script o notebook.

Flujo:  imagen RGB -> segmentación (tamaño y bbox) -> modelo de calidad ->
        si la confianza es menor que el umbral, se devuelve "No seguro".
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.config import (CNN_IMG_SIZE, LOW_CONFIDENCE_THRESHOLD, MODELS_DIR, PROCESSED_DIR,
                        QUALITY_CLASSES, SEGMENT_FIX_POLARITY)
from src.data.segmentation import assign_size_class, segment_fruit, segment_instances
from src.data.views import apply_view
from src.features.extract import extract_features
from src.models.metrics import min_cost_decision

UNSURE = "No seguro"
# Por debajo de esta desviación estándar de gris la imagen es casi uniforme
MIN_GRAY_STD = 8.0
CNN_NAME = "CNN (desde cero)"
ML_NAME = "Modelo clásico (HOG + color)"


@dataclass
class Analysis:
    quality: str               # clase de calidad o UNSURE
    top_class: str             # clase más probable (aunque haya abstención)
    confidence: float
    proba: np.ndarray
    size: str
    diameter_norm: float
    bbox: tuple
    inference_ms: float        # tiempo total de análisis
    needs_review: bool         # True si la confianza < umbral, no hay fruta o hay desacuerdo
    no_fruit: bool = False     # imagen uniforme o sin objeto segmentable
    fruit: str | None = None   # indicada por el usuario o reconocida
    fruit_unknown: bool = False
    disagreement: bool = False # los dos modelos de calidad eligen clases distintas
    cautious_class: str = ""   # clase de costo esperado mínimo
    diameter_cm: float | None = None
    stages_ms: dict | None = None


@dataclass
class Bundle:
    """Artefactos que necesita la inferencia, tal como los dejan los notebooks."""

    ml: object
    cnn: object = None
    thresholds: tuple = (0.0, 1.0)
    calib: dict | None = None
    kind: str = "hog_hsv"
    view: str = "full"
    cnn_view: str = "full"
    fruit_model: object = None
    fruit_threshold: float = 0.0
    thresholds_by_fruit: dict | None = None
    cm_factor: float | None = None

    def options(self) -> dict:
        return {"kind": self.kind, "view": self.view, "cnn_view": self.cnn_view,
                "fruit_model": self.fruit_model, "fruit_threshold": self.fruit_threshold,
                "thresholds_by_fruit": self.thresholds_by_fruit, "cm_factor": self.cm_factor}


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def load_bundle(models_dir: Path = MODELS_DIR, processed_dir: Path = PROCESSED_DIR,
                with_cnn: bool = True) -> Bundle:
    import joblib

    models_dir, processed_dir = Path(models_dir), Path(processed_dir)
    ml = joblib.load(models_dir / "best_quality_ml.pkl")
    cnn = None
    if with_cnn and (models_dir / "cnn_quality.keras").exists():
        import tensorflow as tf
        cnn = tf.keras.models.load_model(models_dir / "cnn_quality.keras")
    t = _read_json(processed_dir / "size_thresholds.json")
    mcfg = _read_json(models_dir / "inference_config.json")
    ccfg = _read_json(models_dir / "cnn_inference.json")
    calib = {name: (cfg.get("temperature", 1.0), cfg.get("threshold", LOW_CONFIDENCE_THRESHOLD))
             for name, cfg in ((ML_NAME, mcfg), (CNN_NAME, ccfg))}
    fruit_path = models_dir / "fruit_model.pkl"
    return Bundle(
        ml=ml, cnn=cnn, thresholds=(t["q33"], t["q66"]), calib=calib,
        kind=mcfg.get("features", "hog_hsv"), view=mcfg.get("view", "full"),
        cnn_view=ccfg.get("view", "full"),
        fruit_model=joblib.load(fruit_path) if fruit_path.exists() else None,
        fruit_threshold=_read_json(models_dir / "fruit_config.json").get("threshold", 0.0),
        thresholds_by_fruit=_read_json(processed_dir / "size_thresholds_by_fruit.json") or None,
        cm_factor=_read_json(models_dir / "scale.json").get("cm_per_unit"),
    )


def apply_temperature(proba: np.ndarray, temperature: float) -> np.ndarray:
    """softmax(log p / T): calibración ajustada en validación (T=1 no cambia nada)."""
    z = np.log(np.clip(proba, 1e-9, 1.0)) / temperature
    q = np.exp(z - z.max())
    return q / q.sum()


def predict_quality(image_rgb: np.ndarray, model_name: str, ml, cnn,
                    temperature: float = 1.0, kind: str = "hog_hsv", view: str = "full",
                    cnn_view: str = "full"):
    """Devuelve (índice_clase, confianza, vector_de_probabilidades)."""
    if model_name == CNN_NAME and cnn is not None:
        x = cv2.resize(apply_view(image_rgb, cnn_view), CNN_IMG_SIZE).astype("float32") / 255.0
        proba = np.asarray(cnn.predict(x[None], verbose=0)[0])
    else:
        feats = extract_features(image_rgb, kind, view)
        proba = np.asarray(ml.predict_proba(feats.reshape(1, -1))[0])
    proba = apply_temperature(proba, temperature)
    idx = int(np.argmax(proba))
    return idx, float(proba[idx]), proba


def analyze(image_rgb: np.ndarray, model_name: str, ml, cnn, thresholds,
            min_confidence: float = LOW_CONFIDENCE_THRESHOLD,
            temperature: float = 1.0, *, kind: str = "hog_hsv", view: str = "full",
            cnn_view: str = "full", fruit: str | None = None, fruit_model=None,
            fruit_threshold: float = 0.0, thresholds_by_fruit: dict | None = None,
            cm_factor: float | None = None, compare: bool = False) -> Analysis:
    """Pipeline completo de una imagen. Mide el tiempo total y por etapa.

    Si `fruit` es None y hay `fruit_model`, la fruta se reconoce; una confianza
    menor que `fruit_threshold` marca la imagen como fruta no reconocida. Con
    `compare=True` y los dos modelos disponibles, un desacuerdo pide revisión.
    """
    t0 = time.perf_counter()
    seg = segment_fruit(image_rgb, fix_polarity=SEGMENT_FIX_POLARITY)
    t1 = time.perf_counter()
    idx, conf, proba = predict_quality(image_rgb, model_name, ml, cnn, temperature,
                                       kind, view, cnn_view)
    t2 = time.perf_counter()

    disagreement = False
    if compare and cnn is not None and ml is not None:
        other = ML_NAME if model_name == CNN_NAME else CNN_NAME
        disagreement = predict_quality(image_rgb, other, ml, cnn, 1.0,
                                       kind, view, cnn_view)[0] != idx

    unknown = False
    if fruit is None and fruit_model is not None:
        feats = extract_features(image_rgb, kind, view).reshape(1, -1)
        pf = fruit_model.predict_proba(feats)[0]
        unknown = bool(pf.max() < fruit_threshold)
        fruit = None if unknown else str(fruit_model.classes_[int(pf.argmax())])
    if thresholds_by_fruit and fruit in thresholds_by_fruit:
        thresholds = tuple(thresholds_by_fruit[fruit])
    size_class = assign_size_class(seg.diameter_norm, thresholds)
    t3 = time.perf_counter()

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    no_fruit = bool(seg.fallback or gray.std() < MIN_GRAY_STD)
    review = conf < min_confidence or no_fruit or unknown or disagreement
    top = QUALITY_CLASSES[idx]
    cautious = QUALITY_CLASSES[int(min_cost_decision(proba[None])[0])]
    cm = None if cm_factor is None or no_fruit else cm_factor * seg.diameter_norm
    return Analysis(quality=UNSURE if review else top, top_class=top, confidence=conf,
                    proba=proba, size=size_class, diameter_norm=seg.diameter_norm,
                    bbox=seg.bbox, inference_ms=(t3 - t0) * 1000.0, needs_review=review,
                    no_fruit=no_fruit, fruit=fruit, fruit_unknown=unknown,
                    disagreement=disagreement, cautious_class=cautious, diameter_cm=cm,
                    stages_ms={"segmentacion": (t1 - t0) * 1e3, "calidad": (t2 - t1) * 1e3,
                               "fruta_y_tamano": (t3 - t2) * 1e3})


def analyze_many(image_rgb: np.ndarray, model_name: str, ml, cnn, thresholds, **options) -> list:
    """Varias frutas en una foto: segmenta cada una y la analiza por separado.

    El tamaño se toma respecto a la foto completa, no al recorte.
    """
    fruit = options.get("fruit")
    by_fruit = options.get("thresholds_by_fruit") or {}
    out = []
    for inst in segment_instances(image_rgb, allow_multiple=True):
        r = analyze(inst["crop_rgb"], model_name, ml, cnn, thresholds, **options)
        r.diameter_norm = float(inst["diameter_norm"])
        r.size = assign_size_class(r.diameter_norm, tuple(by_fruit.get(r.fruit or fruit, thresholds)))
        r.diameter_cm = None
        out.append((inst, r))
    return out


def draw_bbox(image_rgb: np.ndarray, bbox) -> np.ndarray:
    vis = image_rgb.copy()
    x, y, w, h = bbox
    cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 200, 0), max(2, image_rgb.shape[1] // 200))
    return vis
