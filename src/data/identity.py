"""
Identidad declarada en el nombre del archivo
============================================
Varias fotos de una misma fruta o imagen no siempre se parecen (otro ángulo,
rotación de 15°), así que ningún hash las une. El nombre sí lo dice:

- `banana_031_006`: copia girada o volteada 6 de la imagen `banana_031`;
- `foto_57`: cuadro 57 de un video de una sola fruta girando en la mano;
- `..._aug_003`, `rotated_by_15_...`, `vertical_flip_...`: copia aumentada;
- `Captura de pantalla 2026-06-03 113746_014`: copia girada 14 de una captura.

Las copias aumentadas solo pueden usarse para entrenar.
"""

from __future__ import annotations

import re
from pathlib import Path

_AUG_PREFIX = re.compile(r"^(?:(?:aug_\d+|rotated_by_\d+|saltandpepper|translation|vertical_flip|flip)_)+", re.I)
_VIDEO_FRAME = re.compile(r"^foto_\d+$", re.I)
_OLD_CAMERA = re.compile(r"^IMG_20(?:1\d|2[0-5])\d{4}_\d{6}")
_DAY = re.compile(r"IMG[-_](20\d{6})", re.I)
_AUG_SUFFIX = re.compile(r"_aug_?\d+$", re.I)
_OBJECT_SHOT = re.compile(r"^([A-Za-zñÑ]+)_(\d{3})_(\d{3})$")
_OBJECT = re.compile(r"^([A-Za-zñÑ]+)_(\d{3})$")
_CAPTURE_CROP = re.compile(r"^((?:Captura de pantalla|Screen Shot) .+?)_\d{1,3}$", re.I)
# Nombres del conjunto público Fruits-360: imagen_100 y r*_imagen_100.
_FRUITS360 = re.compile(r"^(r\d?_)?\d+_100$", re.I)
_NUMBERED_COPY = re.compile(r"^(\d{3,}) \(\d+\)$")


def is_augmented(name) -> bool:
    stem = Path(str(name)).stem
    return bool(_AUG_PREFIX.search(stem) or _AUG_SUFFIX.search(stem)
                or _OBJECT_SHOT.match(stem) or _CAPTURE_CROP.match(stem))


def capture_day(name) -> str | None:
    """Fecha AAAAMMDD de los nombres `IMG_20251104_...` e `IMG-20251104-WA0001`."""
    found = _DAY.search(Path(str(name)).stem)
    return found.group(1) if found else None


def identity_key(name) -> str:
    """Clave compartida por los archivos que provienen de la misma fruta o foto.

    `name` puede ser la ruta: la carpeta distingue dos videos numerados igual y la
    extensión, dos series (`banana_001.jpg` y `banana_001.jpeg` son frutas distintas).
    """
    path = Path(str(name))
    stem = path.stem
    if _VIDEO_FRAME.match(stem):
        return f"video:{path.parent.name.lower()}"
    base = _AUG_SUFFIX.sub("", _AUG_PREFIX.sub("", stem))
    turn = _FRUITS360.match(base)
    if turn:                              # cuadros de una misma fruta girando
        return f"fruits360:{(turn.group(1) or '').lower()}"
    series = _NUMBERED_COPY.match(base)
    if series:
        return f"serie:{series.group(1)}"
    obj = _OBJECT_SHOT.match(base) or _OBJECT.match(base)
    if obj:
        return f"objeto:{obj.group(1).lower()}_{obj.group(2)}{path.suffix.lower()}"
    crop = _CAPTURE_CROP.match(base)
    if crop:
        base = crop.group(1)
    return f"original:{base.lower()}"


_PUBLIC = re.compile(r"(?:^(?:rotated_by_\d+|saltandpepper|translation|vertical_flip)_)|Screen Shot 2018", re.I)
_FAMILIES = [("objeto_toma", _OBJECT_SHOT), ("captura_pantalla", _CAPTURE_CROP),
             ("foto_numerada", re.compile(r"^foto_\d+", re.I)),
             ("whatsapp", re.compile(r"-WA\d+", re.I)), ("aumentada", _AUG_SUFFIX)]


def is_third_party(name) -> bool:
    """Nombres de conjuntos públicos ("Fruits fresh and rotten for classification",
    de sriramr, y Fruits-360) o fotos con fecha anterior a 2026, cuando el curso reunió
    las suyas: no son fotos propias aunque estén en `data/raw`."""
    stem = Path(str(name)).stem
    return bool(_PUBLIC.search(stem) or _FRUITS360.match(stem) or _OLD_CAMERA.match(stem))


def capture_family(name) -> str:
    """Forma de adquisición que delata el nombre; sirve para medir si se confunde
    con la calidad."""
    if is_third_party(name):
        return "publico_terceros"
    stem = Path(str(name)).stem
    return next((label for label, rx in _FAMILIES if rx.search(stem)), "otra")
