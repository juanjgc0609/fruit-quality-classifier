"""
Lectura y escritura de imágenes con rutas no ASCII
==================================================
`cv2.imread` y `cv2.imwrite` fallan en Windows con tildes o eñes en la ruta y lo
hacen sin lanzar error. Se lee y escribe a través de NumPy.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


HEIF_EXTS = (".heic", ".heif")
try:                                   # fotos de iPhone, si está instalado
    from pillow_heif import register_heif_opener
    register_heif_opener()
    HEIF_AVAILABLE = True
except ImportError:
    HEIF_AVAILABLE = False
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp") + (HEIF_EXTS if HEIF_AVAILABLE else ())


def _read_heif(path, flags: int) -> np.ndarray | None:
    if not HEIF_AVAILABLE:
        return None
    with Image.open(path) as im:
        rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    code = cv2.COLOR_RGB2GRAY if flags == cv2.IMREAD_GRAYSCALE else cv2.COLOR_RGB2BGR
    return cv2.cvtColor(rgb, code)


def imread(path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if not data.size:
        return None
    if Path(path).suffix.lower() in HEIF_EXTS:
        return _read_heif(path, flags)
    return cv2.imdecode(data, flags)


def imwrite(path, image: np.ndarray) -> None:
    ok, buf = cv2.imencode(Path(path).suffix or ".png", image)
    if not ok:
        raise OSError(f"no se pudo codificar {path}")
    buf.tofile(str(path))
