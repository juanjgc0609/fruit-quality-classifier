"""
Grad-CAM para la CNN (explicabilidad de los errores)
====================================================
Resalta las regiones de la imagen que más aumentan la probabilidad de la clase
predicha (Selvaraju et al., 2017). Útil para detectar atajos: si el mapa se
concentra en el fondo y no en la fruta, el modelo está usando el contexto.
"""

from __future__ import annotations

import numpy as np


def gradcam(model, image: np.ndarray, class_idx: int | None = None) -> tuple[np.ndarray, int]:
    """Mapa de calor (H x W en [0, 1]) y clase explicada.

    `image` va en la escala de entrada del modelo. Usa el último mapa espacial de la red,
    que puede ser la salida de una base preentrenada.
    """
    import cv2
    import tensorflow as tf

    spatial = [l for l in model.layers if not isinstance(l, tf.keras.layers.InputLayer)
               and len(l.output.shape) == 4]
    maps = tf.keras.Model(model.inputs, [spatial[-1].output, model.output])
    with tf.GradientTape() as tape:
        features, proba = maps(tf.convert_to_tensor(image[None].astype("float32")), training=False)
        k = int(tf.argmax(proba[0])) if class_idx is None else int(class_idx)
        score = tf.math.log(proba[:, k])
    grads = tape.gradient(score, features)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(weights * features, axis=-1))[0].numpy()
    cam = cv2.resize(cam / (cam.max() + 1e-8), (image.shape[1], image.shape[0]))
    return cam, k
