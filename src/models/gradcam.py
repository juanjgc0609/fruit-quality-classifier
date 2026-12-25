"""
Grad-CAM para la CNN (explicabilidad de los errores)
====================================================
Resalta las regiones de la imagen que más aumentan la probabilidad de la clase
predicha (Selvaraju et al., 2017). Útil para detectar atajos: si el mapa se
concentra en el fondo y no en la fruta, el modelo está usando el contexto.
"""

from __future__ import annotations

import numpy as np


def gradcam(model, image_01: np.ndarray, class_idx: int | None = None,
            conv_layer_name: str | None = None) -> tuple[np.ndarray, int]:
    """Mapa de calor (H x W en [0,1]) y clase explicada para una imagen en [0,1]."""
    import tensorflow as tf

    layers = [l for l in model.layers if isinstance(l, tf.keras.layers.Conv2D)]
    target = (model.get_layer(conv_layer_name) if conv_layer_name else layers[-1])
    x = tf.convert_to_tensor(image_01[None].astype("float32"))

    with tf.GradientTape() as tape:
        h = x
        conv_out = None
        for layer in model.layers:
            if layer.__class__.__name__ == "Sequential":      # bloque de aumento: se omite
                continue
            h = layer(h, training=False)
            if layer is target:
                conv_out = h
                tape.watch(conv_out)
        proba = h
        k = int(tf.argmax(proba[0])) if class_idx is None else int(class_idx)
        score = proba[:, k]
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(weights * conv_out, axis=-1))[0].numpy()
    cam = cam / (cam.max() + 1e-8)
    import cv2
    cam = cv2.resize(cam, (image_01.shape[1], image_01.shape[0]))
    return cam, k
