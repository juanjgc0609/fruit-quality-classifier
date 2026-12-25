"""
Calidad como variable ordinal: Premium < Estándar < Descarte
===========================================================
Una distribución coherente con el orden es **unimodal**: baja a medida que se aleja de
la clase más probable. Si la fruta es Premium, la segunda opción es Estándar y nunca
Descarte. Aquí hay dos formas de garantizarlo:

1. `cumulative_probabilities` y `ordinal_head`: un solo puntaje de deterioro f(x) y dos
   umbrales θ₁ < θ₂ (modelo de umbrales acumulados),

       P(y ≤ k | x) = σ(θ_{k+1} − f(x)),   k = 0, 1.

   Si θ₂ − θ₁ ≥ 2 ln 2, la distribución es unimodal para todo x. Demostración: el caso
   crítico es f = (θ₁+θ₂)/2, donde p₀ = p₂ = σ(−g/2) y p₁ = 1 − 2σ(−g/2), con g = θ₂ − θ₁.
   Allí p₁ ≥ p₀ equivale a σ(−g/2) ≤ 1/3, es decir, g ≥ 2 ln 2. La densidad logística es
   log-cóncava, así que p₂/p₁ y p₁/p₀ crecen con f: a la izquierda del punto medio se
   conserva p₁ ≥ p₂ y a la derecha p₁ ≥ p₀.

2. `unimodal_projection`: corrige la salida de cualquier clasificador nominal sin
   cambiar su decisión.
"""
from __future__ import annotations

import numpy as np

MIN_GAP = 2.0 * float(np.log(2.0))


def cumulative_probabilities(score, theta1: float, gap: float) -> np.ndarray:
    """(n, 3) probabilidades del modelo acumulado; `gap` se eleva a MIN_GAP si es menor."""
    f = np.asarray(score, dtype=float).reshape(-1)
    sigmoid = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))
    c1, c2 = sigmoid(theta1 - f), sigmoid(theta1 + max(gap, MIN_GAP) - f)
    return np.stack([c1, c2 - c1, 1.0 - c2], axis=1)


def is_unimodal(proba, tol: float = 1e-9) -> np.ndarray:
    """True en las filas donde las probabilidades no suben al alejarse de la moda."""
    p = np.asarray(proba, dtype=float)
    out = []
    for row in p:
        k = int(row.argmax())
        out.append(bool(np.all(np.diff(row[:k + 1]) >= -tol) and np.all(np.diff(row[k:]) <= tol)))
    return np.array(out)


def unimodal_projection(proba) -> np.ndarray:
    """Distribución unimodal más cercana en L2 con la misma clase más probable.

    A cada lado de la moda se aplica regresión isotónica: los valores que violan el
    orden se reemplazan por su promedio. La suma sigue siendo 1.
    """
    p = np.array(proba, dtype=float, copy=True)
    if p.ndim == 1:
        return unimodal_projection(p[None])[0]
    from sklearn.isotonic import isotonic_regression

    for i in np.flatnonzero(~is_unimodal(p)):
        k = int(p[i].argmax())
        p[i, :k] = isotonic_regression(p[i, :k], increasing=True) if k else p[i, :k]
        if k < p.shape[1] - 1:
            p[i, k + 1:] = isotonic_regression(p[i, k + 1:], increasing=False)
    return p


def ordinal_head(features, name: str = "calidad"):
    """Salida de Keras con el modelo acumulado. Se entrena con la entropía cruzada
    habitual sobre las tres probabilidades."""
    from tensorflow.keras import layers

    score = layers.Dense(1, name=f"{name}_deterioro")(features)
    return ordinal_layer()(name=name)(score)


def ordinal_layer():
    """Clase de Keras de los umbrales; se crea al pedirla para no importar TensorFlow antes."""
    global _LAYER
    if _LAYER is None:
        import tensorflow as tf

        @tf.keras.utils.register_keras_serializable(package="fruitvision")
        class OrdinalThresholds(tf.keras.layers.Layer):
            def build(self, _):
                self.theta1 = self.add_weight(name="theta1", shape=(), initializer=tf.keras.initializers.Constant(-1.5))
                self.raw_gap = self.add_weight(name="raw_gap", shape=(), initializer=tf.keras.initializers.Constant(1.0))

            def call(self, score):
                gap = MIN_GAP + tf.nn.softplus(self.raw_gap)
                c1 = tf.sigmoid(self.theta1 - score)
                c2 = tf.sigmoid(self.theta1 + gap - score)
                p = tf.concat([c1, c2 - c1, 1.0 - c2], axis=-1)
                return tf.clip_by_value(p, 1e-7, 1.0)

        _LAYER = OrdinalThresholds
    return _LAYER


_LAYER = None
