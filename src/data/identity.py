"""
Identidad declarada en el nombre del archivo
============================================
Varias fotos de una misma fruta o imagen no siempre se parecen (otro ángulo,
rotación de 15°), así que ningún hash las une. El nombre sí lo dice:

- `banana_031_006`: fruta 31, toma 6;
- `..._aug_003`, `rotated_by_15_...`, `vertical_flip_...`: copia aumentada;
- `Captura de pantalla 2026-06-03 113746_014`: recorte 14 de una captura.

Las copias aumentadas solo pueden usarse para entrenar.
"""

from __future__ import annotations

import re
from pathlib import Path

_AUG_PREFIX = re.compile(r"^(?:(?:rotated_by_\d+|saltandpepper|translation|vertical_flip|flip)_)+", re.I)
_AUG_SUFFIX = re.compile(r"_aug_?\d+$", re.I)
_OBJECT_SHOT = re.compile(r"^([A-Za-zñÑ]+)_(\d{3})_(\d{3})$")
_CAPTURE_CROP = re.compile(r"^((?:Captura de pantalla|Screen Shot) .+?)_\d{1,3}$", re.I)


def is_augmented(name) -> bool:
    stem = Path(str(name)).stem
    return bool(_AUG_PREFIX.search(stem) or _AUG_SUFFIX.search(stem))


def identity_key(name) -> str:
    """Clave compartida por los archivos que provienen de la misma fruta o foto."""
    stem = Path(str(name)).stem
    base = _AUG_SUFFIX.sub("", _AUG_PREFIX.sub("", stem))
    obj = _OBJECT_SHOT.match(base)
    if obj:
        return f"objeto:{obj.group(1).lower()}_{obj.group(2)}"
    crop = _CAPTURE_CROP.match(base)
    if crop:
        return f"captura:{crop.group(1).lower()}"
    return f"original:{base.lower()}"


_PUBLIC = re.compile(r"(?:^(?:rotated_by_\d+|saltandpepper|translation|vertical_flip)_)|Screen Shot 2018", re.I)
_FAMILIES = [("objeto_toma", _OBJECT_SHOT), ("captura_pantalla", _CAPTURE_CROP),
             ("foto_numerada", re.compile(r"^foto_\d+", re.I)),
             ("whatsapp", re.compile(r"-WA\d+", re.I)), ("aumentada", _AUG_SUFFIX)]


def is_third_party(name) -> bool:
    """Nombres del conjunto público "Fruits fresh and rotten for classification"
    (Kaggle, sriramr), que no son fotos del equipo aunque estén en `data/raw`."""
    return bool(_PUBLIC.search(Path(str(name)).stem))


def capture_family(name) -> str:
    """Forma de adquisición que delata el nombre; sirve para medir si se confunde
    con la calidad."""
    if is_third_party(name):
        return "publico_terceros"
    stem = Path(str(name)).stem
    return next((label for label, rx in _FAMILIES if rx.search(stem)), "otra")
