"""
Mide la latencia de inferencia por imagen (segmentación + características + modelo).

Uso (en la máquina donde se desplegará, con los modelos ya entrenados):
    python scripts/benchmark_inference.py --images 200
Sin modelos entrenados mide solo el preprocesamiento (segmentación + HOG/HSV),
que es el componente que no depende de los modelos guardados.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import MODELS_DIR  # noqa: E402
from src.data.segmentation import segment_fruit  # noqa: E402
from src.features.extract import extract_features  # noqa: E402


def synthetic(rng, h=480, w=640):
    import cv2
    img = np.full((h, w, 3), 235, np.uint8)
    cv2.circle(img, (w // 2, h // 2), int(rng.integers(80, 180)), tuple(int(v) for v in rng.integers(40, 220, 3)), -1)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=int, default=100)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    imgs = [synthetic(rng) for _ in range(a.images)]
    cfg_path = MODELS_DIR / "inference_config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    kind, view = cfg.get("features", "hog_hsv"), cfg.get("view", "full")
    for im in imgs[:5]:                      # calentamiento
        extract_features(im, kind, view); segment_fruit(im, fix_polarity=True)
    t_seg, t_feat, t_ml = [], [], []
    ml = None
    p = MODELS_DIR / "best_quality_ml.pkl"
    if p.exists():
        import joblib
        ml = joblib.load(p)
    for im in imgs:
        t0 = time.perf_counter(); segment_fruit(im, fix_polarity=True); t1 = time.perf_counter()
        f = extract_features(im, kind, view); t2 = time.perf_counter()
        if ml is not None:
            ml.predict_proba(f.reshape(1, -1))
        t3 = time.perf_counter()
        t_seg.append((t1 - t0) * 1e3); t_feat.append((t2 - t1) * 1e3); t_ml.append((t3 - t2) * 1e3)
    def r(x): return f"mediana {st.median(x):.1f} ms | p95 {np.percentile(x, 95):.1f} ms"
    print(f"N={a.images} imágenes sintéticas 640x480")
    print("segmentación :", r(t_seg))
    print(f"características ({kind}, {view}):", r(t_feat))
    print("XGBoost      :", r(t_ml) if ml is not None else "(sin modelo guardado: omitido)")


if __name__ == "__main__":
    main()
