"""
Aísla la fruta en todas las imágenes de data/external, data/raw y data/public.

    pip install -r requirements-clean.txt
    python scripts/clean_images.py                 # reanuda si se interrumpe
    python scripts/clean_images.py --limit 100     # prueba corta por carpeta

Escribe las imágenes limpias en data/clean/ (los originales no se tocan), el
informe data/clean/report.csv y hojas de contacto de aceptadas y descartadas para
revisarlas a ojo. Si existe el informe, la fase 3 usa las imágenes limpias.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CLEAN_DIR, CLEAN_REPORT, EXTERNAL_DIR, PROJECT_ROOT, PUBLIC_DIR, RAW_DIR  # noqa: E402
from src.data.io import IMAGE_EXTS, imread, imwrite  # noqa: E402
from src.data.public import scan_public, scan_unknown  # noqa: E402
from src.data.isolate import WEIGHTS, FruitIsolator  # noqa: E402

FIELDS = ["source", "ok", "reason", "confidence", "occluded", "sharpness",
          "fruit_px", "diameter_norm", "clean"]


def images(limit: int | None):
    for base in (EXTERNAL_DIR, RAW_DIR):
        for folder in sorted(base.glob("* Quality_Fruits/*")):
            if folder.parent.name.startswith("Mixed") or not folder.is_dir():
                continue
            files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)
            yield from files[:limit]
    public = scan_public(PUBLIC_DIR, PROJECT_ROOT)
    for _, group in public.groupby(["source", "fruit", "quality"]):
        yield from (PROJECT_ROOT / p for p in group["path"].head(limit or len(group)))
    for _, group in scan_unknown(PUBLIC_DIR, PROJECT_ROOT).groupby("species"):
        yield from (PROJECT_ROOT / p for p in group["path"].head(limit or len(group)))


def sheets(rows: list[dict], name: str, per_group: int = 24) -> None:
    """Muestra repartida por carpeta: original a la izquierda, resultado a la derecha."""
    (CLEAN_DIR / "review").mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    groups: dict[str, list] = {}
    for r in rows:
        groups.setdefault(Path(r["source"]).parent.name, []).append(r)
    for folder, items in sorted(groups.items()):
        tiles = []
        for i in rng.permutation(len(items))[:per_group]:
            r = items[i]
            pair = []
            for rel in (r["source"], r["clean"]):
                tile = np.full((200, 200, 3), 128, np.uint8)
                img = imread(PROJECT_ROOT / rel) if rel else None
                if img is not None:
                    s = 200 / max(img.shape[:2])
                    img = cv2.resize(img, None, fx=s, fy=s)
                    tile[:img.shape[0], :img.shape[1]] = img
                pair.append(tile)
            tile = np.hstack(pair)
            cv2.putText(tile, r["reason"], (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
            tiles.append(tile)
        tiles += [np.zeros((200, 400, 3), np.uint8)] * (-len(tiles) % 4)
        sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
        imwrite(CLEAN_DIR / "review" / f"{name}_{folder}.jpg", sheet)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="máximo de imágenes por carpeta")
    ap.add_argument("--weights", default=WEIGHTS)
    args = ap.parse_args()

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    done = set()
    if CLEAN_REPORT.exists():
        with open(CLEAN_REPORT, encoding="utf-8", newline="") as fh:
            done = {r["source"] for r in csv.DictReader(fh)}
    todo = [p for p in images(args.limit) if p.relative_to(PROJECT_ROOT).as_posix() not in done]
    print(f"{len(todo)} imágenes por procesar ({len(done)} ya hechas)")

    if todo:
        isolate = FruitIsolator(args.weights)
        new = not CLEAN_REPORT.exists()
        with open(CLEAN_REPORT, "a", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, FIELDS)
            if new:
                writer.writeheader()
            for n, path in enumerate(todo, 1):
                img = imread(path)
                res = isolate(img) if img is not None else None
                rel = path.relative_to(PROJECT_ROOT).as_posix()
                out = ""
                if res is not None and res.ok:
                    target = CLEAN_DIR / path.relative_to(PROJECT_ROOT / "data")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    imwrite(target, res.image)
                    out = target.relative_to(PROJECT_ROOT).as_posix()
                writer.writerow({
                    "source": rel, "ok": int(bool(out)),
                    "reason": "ilegible" if res is None else res.reason,
                    "confidence": round(getattr(res, "confidence", 0.0), 3),
                    "occluded": round(getattr(res, "occluded", 0.0), 3),
                    "sharpness": round(getattr(res, "sharpness", 0.0), 1),
                    "fruit_px": getattr(res, "fruit_px", 0),
                    "diameter_norm": round(getattr(res, "diameter_norm", 0.0), 5),
                    "clean": out})
                if n % 50 == 0:
                    fh.flush()
                    print(f"  {n}/{len(todo)}", flush=True)

    with open(CLEAN_REPORT, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    by_folder = Counter((Path(r["source"]).parent.as_posix(), r["reason"] or "aceptada") for r in rows)
    for (folder, reason), count in sorted(by_folder.items()):
        print(f"{folder:60s} {reason:18s} {count}")
    sheets([r for r in rows if r["ok"] == "1"], "aceptadas")
    sheets([r for r in rows if r["ok"] != "1"], "descartadas")
    print(f"Revise las hojas en {CLEAN_DIR / 'review'}")


if __name__ == "__main__":
    main()
