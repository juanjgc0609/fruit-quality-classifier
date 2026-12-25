"""
Reconocimiento de la fruta con opción de rechazo
================================================
Un clasificador cerrado siempre elige una de sus frutas: un limón o una pera
saldrían como la especie más parecida. Aquí se entrena además una clase "otra" con
frutas ajenas al proyecto (*outlier exposure*) y se exige una confianza mínima. Si la
fruta no se reconoce, la aplicación no informa calidad.

Los rasgos son los de MobileNetV2 preentrenada en ImageNet, congelada. Solo se usan
para reconocer la especie, no para decidir la calidad.
"""
from __future__ import annotations

import cv2
import numpy as np

UNKNOWN = "otra"
SIZE = 224


class Embedder:
    """Imagen RGB -> 1280 rasgos normalizados. Carga la red al usarse por primera vez."""

    def __init__(self, weights="imagenet"):
        self.weights = weights
        self._net = None

    def __getstate__(self):
        return {"weights": self.weights, "_net": None}

    def __call__(self, images_rgb, batch: int = 32) -> np.ndarray:
        import tensorflow as tf

        if self._net is None:
            self._net = tf.keras.applications.MobileNetV2(
                input_shape=(SIZE, SIZE, 3), include_top=False, weights=self.weights, pooling="avg")
        out, chunk = [], []

        def flush():
            if chunk:
                x = np.stack(chunk).astype("float32") / 127.5 - 1.0
                out.append(self._net(x, training=False).numpy())
                chunk.clear()

        for image in images_rgb:
            chunk.append(cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA))
            if len(chunk) == batch:
                flush()
        flush()
        z = np.concatenate(out)
        return z / np.linalg.norm(z, axis=1, keepdims=True).clip(1e-9)


class FruitRecognizer:
    """Regresión logística multiclase con clase "otra" y umbral sobre max p(fruta conocida)."""

    def __init__(self, embedder=None):
        self.embedder = embedder or Embedder()
        self.threshold = 0.0

    def fit(self, z_known, fruits, z_unknown=None):
        from sklearn.linear_model import LogisticRegression

        x, y = np.asarray(z_known), np.asarray(fruits, dtype=object)
        if z_unknown is not None and len(z_unknown):
            x = np.concatenate([x, z_unknown])
            y = np.concatenate([y, np.full(len(z_unknown), UNKNOWN, dtype=object)])
        self.model = LogisticRegression(C=10, max_iter=3000, class_weight="balanced").fit(x, y.astype(str))
        self.known = [c for c in self.model.classes_ if c != UNKNOWN]
        return self

    def scores(self, z) -> tuple[np.ndarray, np.ndarray]:
        """(fruta conocida más probable, su probabilidad)."""
        p = self.model.predict_proba(z)
        columns = [list(self.model.classes_).index(c) for c in self.known]
        p = p[:, columns]
        return np.array(self.known, dtype=object)[p.argmax(1)], p.max(1)

    def calibrate(self, z_val, accept: float = 0.95) -> float:
        """Umbral que acepta `accept` de las frutas conocidas de validación."""
        self.threshold = float(np.quantile(self.scores(z_val)[1], 1 - accept))
        return self.threshold

    def recognize(self, image_rgb) -> tuple[str | None, float]:
        """(fruta, confianza); la fruta es None si no se reconoce."""
        name, conf = self.scores(self.embedder([image_rgb]))
        return (str(name[0]) if conf[0] >= self.threshold else None), float(conf[0])
