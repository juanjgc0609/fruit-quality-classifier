"""
Auditoría de archivos antes de particionar
==========================================
Descarta lo que no debe entrar al experimento y deja constancia del motivo:
archivos ilegibles, demasiado pequeños, casi negros o quemados, en escala de
grises (copias sin color de fotos existentes), marcados como generados por IA en
sus metadatos, copias exactas y copias exactas con etiquetas contradictorias.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.data.io import imread

MIN_SIDE = 64                  # lado mínimo en píxeles
DARK_MEAN = 20.0               # brillo medio por debajo del cual no se ve la fruta
BURNT_FRACTION = 0.97          # fracción de píxeles saturados en blanco
GRAY_CHANNEL_DIFF = 2.0        # diferencia media entre canales de una imagen sin color
AI_MARKERS = (b"trainedAlgorithmicMedia", b"c2pa.created", b"compositeWithTrainedAlgorithmicMedia")


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def has_ai_marker(path, head: int = 1 << 18) -> bool:
    """Busca marcas C2PA/IPTC de imagen sintética al inicio del archivo.

    La ausencia de la marca no prueba que la imagen sea real: la mayoría de las
    herramientas permiten eliminar los metadatos.
    """
    with open(path, "rb") as f:
        data = f.read(head)
    return any(m in data for m in AI_MARKERS)


def image_issue(path) -> str | None:
    """Motivo de exclusión de una imagen, o None si es utilizable."""
    img = imread(path)
    if img is None:
        return "ilegible"
    if min(img.shape[:2]) < MIN_SIDE:
        return "muy_pequena"
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if gray.mean() < DARK_MEAN:
        return "muy_oscura"
    if (gray >= 252).mean() > BURNT_FRACTION:
        return "sobreexpuesta"
    b, g, r = (img[..., i].astype(np.int16) for i in range(3))
    if (np.abs(b - g).mean() + np.abs(g - r).mean()) / 2 < GRAY_CHANNEL_DIFF:
        return "sin_color"
    if has_ai_marker(path):
        return "marca_ia"
    return None


def audit(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Devuelve (filas utilizables con `sha256`, filas excluidas con `motivo`).

    Requiere las columnas `abs_path` y `quality`.
    """
    df = df.copy()
    df["motivo"] = [image_issue(p) for p in df["abs_path"]]
    df["sha256"] = [file_sha256(p) for p in df["abs_path"]]
    ok = df["motivo"].isna()

    # Mismo archivo con etiquetas distintas: no hay forma de saber cuál es la buena.
    n_labels = df[ok].groupby("sha256")["quality"].nunique()
    conflict = ok & df["sha256"].isin(n_labels[n_labels > 1].index)
    df.loc[conflict, "motivo"] = "etiqueta_contradictoria"
    ok = df["motivo"].isna()

    repeated = df[ok].sort_values("abs_path", key=lambda s: s.map(str)).duplicated("sha256")
    df.loc[repeated[repeated].index, "motivo"] = "copia_exacta"

    kept = df[df["motivo"].isna()].drop(columns="motivo").reset_index(drop=True)
    dropped = df[df["motivo"].notna()].reset_index(drop=True)
    return kept, dropped


def capture_time(path) -> float | None:
    """Instante de captura: EXIF DateTimeOriginal o la fecha del nombre del archivo."""
    import re
    from datetime import datetime

    from PIL import Image

    try:
        with Image.open(path) as im:
            exif = im.getexif()
            value = exif.get_ifd(0x8769).get(36867) or exif.get(306)
        if value:
            return datetime.strptime(str(value), "%Y:%m:%d %H:%M:%S").timestamp()
    except (OSError, ValueError, SyntaxError):
        pass
    m = re.search(r"(20\d{6})[_-]?(\d{6})", Path(path).stem)
    if m:
        try:
            return datetime.strptime("".join(m.groups()), "%Y%m%d%H%M%S").timestamp()
        except ValueError:
            return None
    return None
