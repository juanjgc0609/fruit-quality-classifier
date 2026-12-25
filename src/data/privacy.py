"""
Privacidad de las fotos propias
===============================
Las fotos tomadas con celular llevan metadatos EXIF que pueden incluir la
ubicación GPS exacta del puesto o de la vivienda, el modelo del dispositivo y la
fecha. Antes de incorporar una foto al dataset se re-escribe SOLO el contenido de
píxeles (sin EXIF), y se verifica que no queden coordenadas.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

_GPS_IFD = 0x8825  # puntero al bloque GPS dentro del EXIF


def has_gps(path) -> bool:
    """True si la imagen contiene coordenadas GPS en su EXIF."""
    with Image.open(path) as im:
        exif = im.getexif()
        return bool(exif.get_ifd(_GPS_IFD)) if exif else False


def strip_metadata(src, dst) -> Path:
    """Guarda una copia de `src` en `dst` sin EXIF ni otros metadatos."""
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as original:
        fmt = (original.format or "JPEG").upper()
        # La orientación vive en el EXIF: se aplica a los píxeles antes de borrarlo.
        im = ImageOps.exif_transpose(original)
        pixels = im if im.mode in ("RGB", "L", "RGBA") else im.convert("RGB")
        clean = Image.fromarray(np.asarray(pixels))
        clean.save(dst, format=fmt, quality=95) if fmt == "JPEG" else clean.save(dst, format=fmt)
    return dst


def sanitize_folder(src_dir, dst_dir) -> dict:
    """Limpia todas las imágenes de una carpeta; devuelve conteos de auditoría."""
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    stats = {"procesadas": 0, "con_gps_antes": 0, "con_gps_despues": 0}
    for p in sorted(src_dir.rglob("*")):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
            continue
        stats["con_gps_antes"] += int(has_gps(p))
        out = strip_metadata(p, dst_dir / p.relative_to(src_dir))
        stats["con_gps_despues"] += int(has_gps(out))
        stats["procesadas"] += 1
    return stats
