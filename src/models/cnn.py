"""
Redes de calidad y su entrenamiento
===================================
Todas reciben imágenes RGB en [0, 255] y devuelven P(Premium), P(Estándar), P(Descarte)
con el modelo ordinal de `src.models.ordinal`: la clase intermedia siempre queda entre
las otras dos.

* `baseline`: tres bloques Conv–BN–MaxPool, la CNN simple del enunciado.
* `residual`: bloques residuales con atención por canal (*squeeze-and-excitation*),
  también entrenada desde cero. La suma x + F(x) deja pasar el gradiente en redes más
  profundas y la atención pondera los canales útiles (p. ej. manchas pardas).
* `transfer`: MobileNetV2 preentrenada en ImageNet, con cabeza propia.
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow.keras import callbacks, layers, models, regularizers

from src.models.ordinal import ordinal_head

WHITE = 255.0


@tf.keras.utils.register_keras_serializable(package="fruitvision")
class CaptureJitter(layers.Layer):
    """Alteraciones que cambian la toma y no la fruta; solo actúan al entrenar.

    * Muesca blanca en el borde: imita el hueco de un dedo en cualquier clase, para que
      la muesca no delate las fotos en que la fruta estaba en la mano.
    * Pérdida de resolución: evita que nitidez o recompresión sirvan de pista.
    * Brillo. El tono no se toca: el color es señal de calidad.
    """

    def __init__(self, notch=0.35, blur=0.35, brightness=0.12, **kwargs):
        super().__init__(**kwargs)
        self.notch, self.blur, self.brightness = notch, blur, brightness

    def get_config(self):
        return {**super().get_config(), "notch": self.notch, "blur": self.blur, "brightness": self.brightness}

    def call(self, x, training=False):
        if not training:
            return x
        n, h, w = tf.shape(x)[0], x.shape[1], x.shape[2]
        u = lambda lo, hi: tf.random.uniform((n, 1, 1, 1), lo, hi)

        factor = tf.random.uniform((), 0.35, 0.8)
        small = tf.image.resize(x, tf.cast(tf.stack([h * factor, w * factor]), tf.int32), method="area")
        low = tf.reshape(tf.image.resize(small, (h, w)), tf.shape(x))
        x = tf.where(u(0, 1) < self.blur, low, x)

        fruit = tf.reduce_min(x, axis=-1, keepdims=True) < 245.0
        x = tf.where(fruit, tf.clip_by_value(x * u(1 - self.brightness, 1 + self.brightness), 0.0, 255.0), x)

        yy, xx = tf.meshgrid(tf.linspace(0.0, 1.0, h), tf.linspace(0.0, 1.0, w), indexing="ij")
        yy, xx = yy[None, :, :, None], xx[None, :, :, None]
        angle, radius = u(0, 2 * np.pi), u(0.34, 0.48)
        cy, cx = 0.5 + radius * tf.sin(angle), 0.5 + radius * tf.cos(angle)
        inside = ((yy - cy) / u(0.04, 0.13)) ** 2 + ((xx - cx) / u(0.04, 0.13)) ** 2 < 1.0
        return tf.where(inside & (u(0, 1) < self.notch), WHITE, x)


def augmentation(name: str = "aumento"):
    fill = dict(fill_mode="constant", fill_value=WHITE)
    return models.Sequential([layers.RandomFlip("horizontal_and_vertical"),
                              layers.RandomRotation(0.5, **fill), layers.RandomZoom(0.15, **fill),
                              CaptureJitter()], name=name)


def _start(size, augment):
    inputs = layers.Input((size, size, 3))
    return inputs, augmentation()(inputs) if augment else inputs


def baseline(size: int = 128, augment: bool = True):
    inputs, x = _start(size, augment)
    x = layers.Rescaling(1 / 127.5, offset=-1.0)(x)
    for filters in (32, 64, 128):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.MaxPooling2D()(layers.BatchNormalization()(x))
    x = layers.Dense(128, activation="relu")(layers.GlobalAveragePooling2D()(x))
    return models.Model(inputs, ordinal_head(layers.Dropout(0.5)(x)), name="cnn_simple")


def residual(size: int = 128, augment: bool = True, filters=(32, 64, 128, 192)):
    l2 = regularizers.l2(1e-4)

    def conv(x, f, kernel=3, stride=1):
        x = layers.Conv2D(f, kernel, strides=stride, padding="same", use_bias=False, kernel_regularizer=l2)(x)
        return layers.BatchNormalization()(x)

    inputs, x = _start(size, augment)
    x = layers.ReLU()(conv(layers.Rescaling(1 / 127.5, offset=-1.0)(x), filters[0], stride=2))
    for i, f in enumerate(filters):
        stride = 1 if i == 0 else 2
        shortcut = x if stride == 1 else conv(x, f, kernel=1, stride=stride)
        y = conv(layers.ReLU()(conv(x, f, stride=stride)), f)
        gate = layers.Dense(f // 8, activation="relu")(layers.GlobalAveragePooling2D()(y))
        gate = layers.Reshape((1, 1, f))(layers.Dense(f, activation="sigmoid")(gate))
        x = layers.ReLU()(layers.Add()([shortcut, layers.Multiply()([y, gate])]))
    # El promedio resume el estado general; el máximo conserva una mancha pequeña.
    x = layers.Concatenate()([layers.GlobalAveragePooling2D()(x), layers.GlobalMaxPooling2D()(x)])
    return models.Model(inputs, ordinal_head(layers.Dropout(0.4)(x)), name="cnn_residual")


def transfer(size: int = 160, weights="imagenet", augment: bool = True):
    inputs, x = _start(size, augment)
    base = tf.keras.applications.MobileNetV2(input_shape=(size, size, 3), include_top=False,
                                             weights=weights)
    base.trainable = False
    x = base(layers.Rescaling(1 / 127.5, offset=-1.0)(x), training=False)
    x = layers.GlobalAveragePooling2D()(x)
    return models.Model(inputs, ordinal_head(layers.Dropout(0.3)(x)), name="mobilenet_ajustada")


def unfreeze(model, keep_frozen: int = 54) -> None:
    """Libera la base salvo las primeras capas (bordes y texturas genéricas) y BatchNorm,
    cuyas estadísticas se degradan con lotes pequeños."""
    base = next(l for l in model.layers if l.name.startswith("mobilenetv2"))
    base.trainable = True
    for i, layer in enumerate(base.layers):
        layer.trainable = i >= keep_frozen and not isinstance(layer, layers.BatchNormalization)


def sample_weights(y, groups=None) -> np.ndarray:
    """Cada fruta distinta pesa lo mismo dentro de su clase y cada clase pesa lo mismo.

    w_i ∝ 1/|g_i|, normalizado para que Σ_{y_i=k} w_i = N/K. Una ráfaga de veinte tomas
    no vale veinte frutas.
    """
    y = np.asarray(y)
    w = np.ones(len(y))
    if groups is not None:
        _, inverse, count = np.unique(np.asarray(groups), return_inverse=True, return_counts=True)
        w = 1.0 / count[inverse]
    classes = np.unique(y)
    for k in classes:
        w[y == k] *= len(y) / (len(classes) * w[y == k].sum())
    return w.astype("float32")


def fit(model, x, y, w, x_val, y_val, w_val, epochs: int, lr: float, patience: int = 10,
        batch: int = 32, verbose: int = 2):
    """AdamW con decaimiento coseno y parada por pérdida de validación."""
    steps = max(1, int(np.ceil(len(x) / batch)))
    schedule = tf.keras.optimizers.schedules.CosineDecay(lr, epochs * steps, alpha=0.02)
    model.compile(tf.keras.optimizers.AdamW(schedule, weight_decay=1e-4, clipnorm=1.0),
                  loss="sparse_categorical_crossentropy", weighted_metrics=[], metrics=["accuracy"])
    stop = callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)
    history = model.fit(x, y, sample_weight=w, validation_data=(x_val, y_val, w_val), epochs=epochs,
                        batch_size=batch, callbacks=[stop], verbose=verbose)
    return history.history


def predict_tta(model, x, batch: int = 64) -> np.ndarray:
    """Promedio de la imagen y sus tres volteos. El promedio de distribuciones ordinales
    puede dejar de ser unimodal; la proyección se aplica al calibrar."""
    x = np.asarray(x)
    views = (x, x[:, ::-1], x[:, :, ::-1], x[:, ::-1, ::-1])
    return np.mean([model.predict(v, batch_size=batch, verbose=0) for v in views], axis=0)
