"""
Detección de casi-duplicados (anti-fuga de datos)
=================================================
El dataset Kaggle contiene ráfagas de fotos de la MISMA fruta física (tomadas
con segundos de diferencia). Si esas fotos casi idénticas caen unas en train y
otras en test, los modelos "memorizan" frutas concretas en vez de generalizar,
inflando las métricas (fuga de datos / data leakage).

Este módulo asigna a cada imagen un `group_id` tal que todas las fotos
casi-idénticas comparten grupo. Luego el split se hace POR GRUPO (todas las
fotos de una fruta van a la misma partición), eliminando la fuga.

Método: componentes conexas de la unión de tres criterios:
  1. dHash de 64 bits a distancia de Hamming <= HAMMING_THR, confirmado por
     píxeles: en fondos lisos el hash casi no distingue una fruta de otra, así
     que además las miniaturas en color deben coincidir en la región de la fruta
     (diferencia media <= PIXEL_DIFF);
  2. el mismo dHash tras rotar o voltear una de las dos imágenes (copias
     aumentadas), a distancia <= ROTATED_THR y con la misma confirmación;
  3. casi igualdad de píxeles, aunque el hash difiera (el ruido en un fondo liso
     cambia muchos bits): diferencia en la región de la fruta <= NEAR_PIXEL_DIFF;
  4. ráfaga por hora de captura: misma carpeta, <= BURST_SECONDS entre tomas y
     parecido visual moderado (<= BURST_HAMMING_THR).
"""

from __future__ import annotations

import cv2
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from tqdm.auto import tqdm

# Umbral de Hamming para considerar dos imágenes "la misma fruta".
# 5 captura ráfagas/recompresiones sin fusionar frutas genuinamente distintas.
HAMMING_THR: int = 5
ROTATED_THR: int = 3
PIXEL_DIFF: float = 20.0
FOREGROUND_DIFF: int = 25       # distancia al color del borde para contar como fruta
THUMB_SIZE: int = 32
NEAR_PIXEL_DIFF: float = 8.0
COARSE_DIFF: float = 6.0        # preselección barata sobre la imagen completa reducida
BURST_SECONDS: float = 3.0
BURST_HAMMING_THR: int = 20


def _bits(img: np.ndarray, size: int) -> int:
    small = cv2.resize(img, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = 0
    for b in (small[:, 1:] > small[:, :-1]).flatten():
        bits = (bits << 1) | int(b)
    return bits


def dhash(path, size: int = 8) -> int | None:
    """Huella perceptual de 64 bits (gradiente horizontal en gris 9x8)."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return None if img is None else _bits(img, size)


def dihedral_hashes(path, size: int = 8) -> list[int] | None:
    """dHash de las 8 orientaciones (4 rotaciones, con y sin volteo)."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    sq = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA)
    return [_bits(np.ascontiguousarray(np.rot90(m, k)), size)
            for m in (sq, sq[:, ::-1]) for k in range(4)]


def thumbnail(path, size: int = THUMB_SIZE) -> tuple[np.ndarray, np.ndarray] | None:
    """Miniatura en color y máscara de lo que difiere del color del borde."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    t = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA).astype(np.int16)
    border = np.concatenate([t[0], t[-1], t[:, 0], t[:, -1]])
    fg = np.abs(t - np.median(border, axis=0)).max(axis=-1) > FOREGROUND_DIFF
    return t, fg


def _orientations(t: np.ndarray):
    return [np.rot90(m, k) for m in (t, t[:, ::-1]) for k in range(4)]


def content_difference(a, b, rotate: bool = False) -> float:
    """Diferencia media de color entre dos miniaturas, solo donde hay contenido.

    Con `rotate` se toma la orientación de `a` que mejor coincide con `b`.
    """
    (ta, fa), (tb, fb) = a, b
    pairs = zip(_orientations(ta), _orientations(fa)) if rotate else [(ta, fa)]
    best = np.inf
    for t, f in pairs:
        m = f | fb
        d = np.abs(t - tb).max(axis=-1)
        best = min(best, float(d[m].mean() if m.any() else d.mean()))
    return best


def _popcount(x: np.ndarray) -> np.ndarray:
    """popcount vectorizado para uint64."""
    x = x - ((x >> 1) & 0x5555555555555555)
    x = (x & 0x3333333333333333) + ((x >> 2) & 0x3333333333333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0F
    return (x * 0x0101010101010101) >> 56


def assign_groups(paths, thr: int = HAMMING_THR, rotated_thr: int | None = ROTATED_THR,
                  times=None, folders=None, pixel_diff: float | None = PIXEL_DIFF) -> np.ndarray:
    """Devuelve un array de `group_id` (int) por imagen.

    `times` (segundos o None) y `folders` (una etiqueta por imagen) activan el
    criterio de ráfaga. Las imágenes únicas o ilegibles forman su propio grupo.
    """
    variants = [dihedral_hashes(p) for p in tqdm(paths, desc="dhash")]
    plain = [dhash(p) for p in paths]
    valid = np.array([h is not None for h in plain])
    H = np.array([h if h is not None else 0 for h in plain], dtype=np.uint64)
    V = np.array([v if v is not None else [0] * 8 for v in variants], dtype=np.uint64)
    n = len(H)
    thumbs = [thumbnail(p) for p in paths]

    def confirmed(i, j, rotate) -> bool:
        return pixel_diff is None or content_difference(thumbs[i], thumbs[j], rotate) <= pixel_diff

    coarse = np.array([cv2.resize(t[0].astype(np.uint8), (8, 8), interpolation=cv2.INTER_AREA).ravel()
                       if t is not None else np.zeros(192) for t in thumbs], dtype=np.float32)

    rows, cols = [], []
    for i in range(n):
        if not valid[i]:
            continue
        near = _popcount(H ^ H[i]).astype(np.int64) <= thr
        near &= valid
        near[i] = False
        linked = {int(j) for j in np.flatnonzero(near) if confirmed(i, int(j), False)}
        if rotated_thr is not None:
            turned = _popcount(V ^ V[i, 0]).astype(np.int64).min(axis=1) <= rotated_thr
            linked |= {int(j) for j in np.flatnonzero(turned & valid)
                       if j != i and int(j) not in linked and confirmed(i, int(j), True)}
        if pixel_diff is not None:
            close = np.flatnonzero((np.abs(coarse - coarse[i]).mean(axis=1) <= COARSE_DIFF) & valid)
            linked |= {int(j) for j in close if j != i and int(j) not in linked
                       and content_difference(thumbs[i], thumbs[j]) <= min(NEAR_PIXEL_DIFF, pixel_diff)}
        rows += [i] * len(linked)
        cols += sorted(linked)

    if times is not None and folders is not None:
        order = sorted((i for i in range(n) if valid[i] and times[i] is not None),
                       key=lambda i: (str(folders[i]), times[i]))
        for i, j in zip(order, order[1:]):
            if (folders[i] == folders[j] and times[j] - times[i] <= BURST_SECONDS
                    and bin(int(H[i] ^ H[j])).count("1") <= BURST_HAMMING_THR):
                rows.append(i)
                cols.append(j)

    g = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    _, labels = connected_components(g, directed=False)
    return labels
