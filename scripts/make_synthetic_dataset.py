"""
Dataset SINTÉTICO para probar el pipeline de extremo a extremo (humo)
=====================================================================
Genera imágenes de "frutas" (elipses con manchas) con la MISMA estructura de
carpetas que el dataset real, para poder ejecutar los notebooks y detectar
errores de código sin descargar Kaggle ni usar fotos propias.

NO sirve para medir desempeño: las cifras sobre estos datos no significan nada.

Uso:  python scripts/make_synthetic_dataset.py --root <repo> [--n 40]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

FRUITS = {"Apple": (200, 40, 40), "Banana": (230, 210, 60), "Lime": (90, 190, 70)}
FOLDERS = {"Good": 0, "Regular": 1, "Bad": 2}      # nivel de daño


def draw(rng, fruit, level, size, bg):
    h, w = size
    img = np.full((h, w, 3), bg, np.uint8)
    img = np.clip(img.astype(int) + rng.integers(-6, 7, img.shape), 0, 255).astype(np.uint8)
    cx, cy = int(w * rng.uniform(0.42, 0.58)), int(h * rng.uniform(0.42, 0.58))
    scale = rng.uniform(0.18, 0.36)
    ax = int(w * scale * (1.6 if fruit == "Banana" else 1.0))
    ay = int(h * scale)
    base = np.array(FRUITS[fruit], float) * rng.uniform(0.85, 1.1)
    cv2.ellipse(img, (cx, cy), (ax, ay), rng.uniform(-20, 20), 0, 360,
                tuple(int(c) for c in np.clip(base, 0, 255)), -1)
    n_spots = {0: rng.integers(0, 2), 1: rng.integers(3, 7), 2: rng.integers(9, 16)}[level]
    for _ in range(int(n_spots)):
        dx, dy = rng.uniform(-0.8, 0.8) * ax, rng.uniform(-0.8, 0.8) * ay
        r = int(max(2, rng.uniform(0.08, 0.2 if level < 2 else 0.3) * min(ax, ay)))
        cv2.circle(img, (int(cx + dx), int(cy + dy)), r, (50, 30, 20), -1)
    return cv2.GaussianBlur(img, (3, 3), 0)


def burst(img, rng, k):
    out = [img]
    for _ in range(k):
        a = np.clip(img.astype(float) * rng.uniform(0.97, 1.03) + rng.normal(0, 1.0, img.shape), 0, 255)
        out.append(a.astype(np.uint8))
    return out


def build(root: Path, n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    for source, base_dir, bg, size, mix in (
        ("kaggle", root / "data/external", (245, 245, 245), (160, 160), True),
        ("propio", root / "data/raw", (170, 170, 175), (200, 150), False),
    ):
        for folder, level in FOLDERS.items():
            # Kaggle casi no tiene Regular y el propio sí: reproduce la confusión fuente-clase.
            k = n if not (source == "kaggle" and folder == "Regular") else max(4, n // 8)
            if source == "propio" and folder != "Regular":
                k = max(6, n // 4)
            for fruit in FRUITS:
                d = base_dir / f"{folder} Quality_Fruits" / f"{fruit}_{folder}"
                d.mkdir(parents=True, exist_ok=True)
                for i in range(k):
                    im = draw(rng, fruit, level, size, bg)
                    for j, v in enumerate(burst(im, rng, 1 if i % 5 == 0 else 0)):
                        cv2.imwrite(str(d / f"{source}_{fruit}_{folder}_{i:03d}_{j}.jpg"),
                                    cv2.cvtColor(v, cv2.COLOR_RGB2BGR))
        if mix:
            d = base_dir / "Mixed Qualit_Fruits" / "Apple_Mixed"
            d.mkdir(parents=True, exist_ok=True)
            for i in range(max(4, n // 6)):
                canvas = np.full((300, 400, 3), bg, np.uint8)
                for (x0, y0) in ((20, 20), (210, 30), (110, 160)):
                    t = draw(rng, "Apple", int(rng.integers(0, 3)), (120, 120), bg)
                    canvas[y0:y0 + 120, x0:x0 + 120] = t
                cv2.imwrite(str(d / f"mixed_{i:03d}.jpg"), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def add_defects(root: Path, seed: int = 1):
    """Casos que la auditoría debe detectar, más medidas y fotos fuera de catálogo."""
    rng = np.random.default_rng(seed)
    good = sorted((root / "data/external/Good Quality_Fruits/Apple_Good").glob("*.jpg"))
    bad = root / "data/external/Bad Quality_Fruits/Apple_Bad"
    (good[0].parent / "copia_exacta.jpg").write_bytes(good[0].read_bytes())
    (bad / "contradictoria.jpg").write_bytes(good[1].read_bytes())
    img = cv2.imread(str(good[2]))
    cv2.imwrite(str(good[2].parent / "girada.jpg"), np.ascontiguousarray(np.rot90(img)))
    cv2.imwrite(str(good[2].parent / "gris.jpg"), cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    (good[2].parent / "ilegible.jpg").write_bytes(b"no es una imagen")

    # Nombres que declaran identidad: tomas de una fruta, copias aumentadas e imágenes públicas.
    mine = root / "data/raw/Bad Quality_Fruits/Apple_Bad"
    for i in range(6):
        for shot in range(4):
            im = draw(rng, "Apple", 2, (200, 150), (170, 170, 175))
            cv2.imwrite(str(mine / f"apple_{i:03d}_{shot:03d}.jpg"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
        im = draw(rng, "Apple", 2, (200, 150), (170, 170, 175))
        for name in (f"manzana{i}_aug_1.jpg", f"manzana{i}_aug_2.jpg", f"rotated_by_15_Screen Shot 2018-06-07 {i}.jpg"):
            noisy = np.clip(im.astype(int) + rng.integers(-40, 41, im.shape), 0, 255).astype(np.uint8)
            cv2.imwrite(str(mine / name), cv2.cvtColor(noisy, cv2.COLOR_RGB2BGR))

    own = sorted((root / "data/raw").rglob("propio_*.jpg"))[:36]
    ann = root / "data/annotations"
    ann.mkdir(parents=True, exist_ok=True)
    lines = ["filename,objeto,diametro_cm"]
    for i, p in enumerate(own):
        lines.append(f"{p.relative_to(root / 'data/raw').as_posix()},f{i // 3},{rng.uniform(5, 9):.1f}")
    (ann / "medidas_cm.csv").write_text("\n".join(lines) + "\n")
    unk = root / "data/external_unknown"
    unk.mkdir(parents=True, exist_ok=True)
    for i in range(8):
        cv2.imwrite(str(unk / f"otro_{i}.jpg"), rng.integers(0, 256, (120, 120, 3), dtype=np.uint8))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args()
    build(Path(a.root), a.n)
    add_defects(Path(a.root))
    print("dataset sintético en", a.root)
