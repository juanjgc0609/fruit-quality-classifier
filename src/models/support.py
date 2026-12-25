"""
¿Hay ejemplos para juzgar esta variedad?
========================================
En FruitNet un tercio de las manzanas buenas es verde y ninguna de las malas lo es, y algo
parecido pasa con las naranjas. Un modelo entrenado ahí puede aprender "verde = Premium".
Aquí se cuenta, por fruta y grupo de color, cuántas frutas distintas hay de cada calidad
en entrenamiento. Si falta una calidad, la aplicación pide revisión: el modelo nunca vio
con qué comparar.
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

MIN_EXAMPLES = 10


def color_group(image_rgb: np.ndarray) -> str:
    """'verde' si más del 60 % de la fruta tiene tono verde; 'otro' en caso contrario."""
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    fruit = (image_rgb.min(2) < 245) & (hsv[..., 1] > 50)
    if fruit.sum() < 50:
        return "otro"
    hue = hsv[..., 0][fruit]
    return "verde" if np.mean((hue > 28) & (hue < 90)) > 0.6 else "otro"


def support_table(fruit, color, quality, groups) -> dict[str, dict[str, int]]:
    """{'Apple|verde': {'Premium': n, ...}} con n = frutas distintas (grupos)."""
    df = pd.DataFrame({"clave": [f"{f}|{c}" for f, c in zip(fruit, color)],
                       "calidad": list(quality), "grupo": list(groups)})
    table = df.groupby(["clave", "calidad"])["grupo"].nunique().unstack(fill_value=0)
    return {k: {q: int(n) for q, n in row.items()} for k, row in table.iterrows()}


def missing_classes(table: dict | None, fruit: str | None, color: str, classes) -> list[str]:
    """Calidades sin ejemplos suficientes para esa fruta y color."""
    if not table or fruit is None:
        return []
    row = table.get(f"{fruit}|{color}", {})
    return [q for q in classes if row.get(q, 0) < MIN_EXAMPLES]
