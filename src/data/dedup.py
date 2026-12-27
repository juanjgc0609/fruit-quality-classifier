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
  4. ráfaga por hora de captura: misma carpeta y <= BURST_SECONDS entre tomas
     seguidas, sin exigir parecido. En FruitNet la misma fruta cambia de pose con
     4 s de diferencia. Puede unir dos frutas vecinas; eso cuesta variedad, pero
     separar dos poses de una misma fruta sería fuga.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from tqdm.auto import tqdm

from src.data.identity import identity_key
from src.data.io import imread

# Umbral de Hamming para considerar dos imágenes "la misma fruta".
# 5 captura ráfagas/recompresiones sin fusionar frutas genuinamente distintas.
HAMMING_THR: int = 5
ROTATED_THR: int = 3
PIXEL_DIFF: float = 20.0
FOREGROUND_DIFF: int = 25       # distancia al color del borde para contar como fruta
THUMB_SIZE: int = 32
NEAR_PIXEL_DIFF: float = 8.0
COARSE_DIFF: float = 6.0        # preselección barata sobre la imagen completa reducida
BURST_SECONDS: float = 10.0


def _bits(img: np.ndarray, size: int) -> int:
    small = cv2.resize(img, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = 0
    for b in (small[:, 1:] > small[:, :-1]).flatten():
        bits = (bits << 1) | int(b)
    return bits


def dhash(path, size: int = 8) -> int | None:
    """Huella perceptual de 64 bits (gradiente horizontal en gris 9x8)."""
    img = imread(path, cv2.IMREAD_GRAYSCALE)
    return None if img is None else _bits(img, size)


def dihedral_hashes(path, size: int = 8) -> list[int] | None:
    """dHash de las 8 orientaciones (4 rotaciones, con y sin volteo)."""
    img = imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    sq = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA)
    return [_bits(np.ascontiguousarray(np.rot90(m, k)), size)
            for m in (sq, sq[:, ::-1]) for k in range(4)]


def thumbnail(path, size: int = THUMB_SIZE) -> tuple[np.ndarray, np.ndarray] | None:
    """Miniatura en color y máscara de lo que difiere del color del borde."""
    img = imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return None
    t = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA).astype(np.int16)
    border = np.concatenate([t[0], t[-1], t[:, 0], t[:, -1]])
    fg = np.abs(t - np.median(border, axis=0)).max(axis=-1) > FOREGROUND_DIFF
    return t, fg


MAX_GROUP = 100      # por encima, se sospecha encadenamiento
_CACHE: dict = {}


def _orientations(t: np.ndarray):
    return [np.rot90(m, k) for m in (t, t[:, ::-1]) for k in range(4)]


def content_difference(a, b, rotate: bool = False) -> float:
    """Diferencia media de color entre dos miniaturas, solo donde hay contenido.

    Con `rotate` se toma la orientación de `a` que mejor coincide con `b`.
    """
    (ta, fa), (tb, fb) = a, b
    pairs = zip(_orientations(ta), _orientations(fa)) if rotate else [(ta, fa)]
    return min(float(_differences(t, f, tb[None], fb[None])[0]) for t, f in pairs)


def _differences(t: np.ndarray, f: np.ndarray, others: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """`content_difference` de una miniatura contra muchas, sin bucle en Python."""
    d = np.abs(others - t).max(axis=-1).reshape(len(others), -1).astype(np.float32)
    m = (masks | f).reshape(len(others), -1)
    n = m.sum(axis=1)
    return np.where(n > 0, (d * m).sum(axis=1) / np.maximum(n, 1), d.mean(axis=1))


@lru_cache(maxsize=None)
def _fingerprint(path: str, mtime: float):
    """Huellas de una imagen; se calculan una vez por sesión."""
    variants = dihedral_hashes(path)
    if variants is None:
        return None
    t, f = thumbnail(path)
    coarse = cv2.resize(t.astype(np.uint8), (8, 8), interpolation=cv2.INTER_AREA).ravel()
    return dhash(path), tuple(variants), t, f, coarse


def fingerprint(path):
    p = Path(path)
    return _fingerprint(str(p), p.stat().st_mtime if p.exists() else 0.0)


def _popcount(x: np.ndarray) -> np.ndarray:
    """popcount vectorizado para uint64."""
    x = x - ((x >> 1) & 0x5555555555555555)
    x = (x & 0x3333333333333333) + ((x >> 2) & 0x3333333333333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0F
    return (x * 0x0101010101010101) >> 56


class _UnionFind:
    def __init__(self, n: int):
        self.parent = np.arange(n)

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i: int, j: int) -> None:
        a, b = self.find(i), self.find(j)
        if a != b:
            self.parent[max(a, b)] = min(a, b)

    def roots(self) -> np.ndarray:
        p = self.parent
        while True:
            q = p[p]
            if (q == p).all():
                return p
            p = q


def assign_groups(paths, thr: int = HAMMING_THR, rotated_thr: int | None = ROTATED_THR,
                  times=None, folders=None, pixel_diff: float | None = PIXEL_DIFF,
                  blocks=None, keys=None, max_group: int | None = MAX_GROUP) -> np.ndarray:
    """`_link` con protección contra el encadenamiento.

    La unión es transitiva: con miles de fotos parecidas, A≈B≈C≈... puede juntar
    frutas distintas en un grupo enorme. Los grupos de más de `max_group` imágenes
    se vuelven a calcular con un umbral de píxel más estricto (las identidades
    declaradas y las ráfagas se conservan). El resultado se guarda en memoria.
    """
    paths = [str(p) for p in paths]
    frozen = tuple(None if x is None else tuple(x) for x in (times, folders, blocks, keys))
    stamp = tuple(Path(p).stat().st_mtime if Path(p).exists() else 0.0 for p in paths)
    cache_key = (tuple(paths), stamp, frozen, thr, rotated_thr, pixel_diff, max_group)
    if cache_key in _CACHE:
        return _CACHE[cache_key].copy()

    groups = _link(paths, thr, rotated_thr, times, folders, pixel_diff, blocks, keys)
    limit = pixel_diff
    while max_group and limit is not None and limit > NEAR_PIXEL_DIFF:
        sizes = np.bincount(groups)
        big = np.flatnonzero(sizes > max_group)
        if not len(big):
            break
        limit = max(NEAR_PIXEL_DIFF, 0.6 * limit)
        print(f"[grupos] {len(big)} grupo(s) con más de {max_group} imágenes; se recalculan con diferencia ≤ {limit:.0f}")
        for g in big:
            idx = np.flatnonzero(groups == g)
            take = lambda x: None if x is None else [x[i] for i in idx]
            sub = _link([paths[i] for i in idx], thr, rotated_thr, take(times), take(folders),
                        limit, take(blocks), take(keys))
            groups[idx] = groups.max() + 1 + sub
    groups = np.unique(groups, return_inverse=True)[1]
    _CACHE[cache_key] = groups
    return groups.copy()


def _link(paths, thr, rotated_thr, times, folders, pixel_diff, blocks, keys,
          chunk: int = 4000) -> np.ndarray:
    """Devuelve un array de `group_id` (int) por imagen.

    `times` (segundos o None) y `folders` activan el criterio de ráfaga. `blocks`
    (una etiqueta por imagen, p. ej. la fruta) limita las comparaciones visuales
    a imágenes del mismo bloque. `keys` (ver `src.data.identity`) une imágenes con
    la misma identidad declarada. Las imágenes únicas o ilegibles forman su
    propio grupo.
    """
    prints = [fingerprint(p) for p in tqdm(paths, desc="huellas")]
    n = len(prints)
    valid = np.array([f is not None for f in prints])
    H = np.zeros(n, np.uint64)
    V = np.zeros((n, 8), np.uint64)
    T = np.zeros((n, THUMB_SIZE, THUMB_SIZE, 3), np.int16)
    F = np.zeros((n, THUMB_SIZE, THUMB_SIZE), bool)
    C = np.zeros((n, 192), np.float32)
    for i, f in enumerate(prints):
        if f is not None:
            H[i], V[i], T[i], F[i], C[i] = f[0], f[1], f[2], f[3], f[4]

    uf = _UnionFind(n)
    if keys is not None:
        first: dict = {}
        for i, key in enumerate(keys):
            uf.union(i, first.setdefault(key, i))

    blocks = np.zeros(n, int) if blocks is None else np.unique(np.asarray(blocks), return_inverse=True)[1]
    near_thr = None if pixel_diff is None else min(NEAR_PIXEL_DIFF, pixel_diff)
    for block in np.unique(blocks):
        members = np.flatnonzero((blocks == block) & valid)
        for pos, i in enumerate(tqdm(members, desc="grupos")):
            later = members[pos + 1:]
            later = later[uf.roots()[later] != uf.find(i)]
            if not len(later):
                continue
            linked = np.zeros(len(later), bool)

            def confirm(select: np.ndarray, limit: float | None, orientations) -> None:
                idx = np.flatnonzero(select & ~linked)
                if limit is None:
                    linked[idx] = True
                    return
                for start in range(0, len(idx), chunk):
                    part = idx[start:start + chunk]
                    j = later[part]
                    ok = np.zeros(len(j), bool)
                    Ts, Fs = T[j, ::2, ::2], F[j, ::2, ::2]
                    for t, f in orientations:
                        # Descarte rápido con 1 de cada 4 píxeles y margen del 50 %.
                        rough = np.flatnonzero(~ok & (_differences(t[::2, ::2], f[::2, ::2], Ts, Fs) <= 1.5 * limit))
                        if len(rough):
                            ok[rough] = _differences(t, f, T[j[rough]], F[j[rough]]) <= limit
                    linked[part[ok]] = True

            upright = [(T[i], F[i])]
            confirm(_popcount(H[later] ^ H[i]).astype(np.int64) <= thr, pixel_diff, upright)
            if rotated_thr is not None:
                turned = _popcount(V[later] ^ V[i, 0]).astype(np.int64).min(axis=1) <= rotated_thr
                confirm(turned, pixel_diff, list(zip(_orientations(T[i]), _orientations(F[i]))))
            if near_thr is not None:
                confirm(np.abs(C[later] - C[i]).mean(axis=1) <= COARSE_DIFF, near_thr, upright)
            for j in later[linked]:
                uf.union(int(i), int(j))

    if times is not None and folders is not None:
        order = sorted((i for i in range(n) if valid[i] and times[i] is not None),
                       key=lambda i: (str(folders[i]), times[i]))
        for i, j in zip(order, order[1:]):
            if folders[i] == folders[j] and times[j] - times[i] <= BURST_SECONDS:
                uf.union(i, j)

    return np.unique(uf.roots(), return_inverse=True)[1]
