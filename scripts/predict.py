"""
Clasifica todas las imágenes de una carpeta y escribe un CSV.

    python scripts/predict.py CARPETA --out resultados.csv [--model cnn] [--fruit Apple]

Usa los mismos artefactos, preprocesamiento y reglas de abstención que la aplicación.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.io import IMAGE_EXTS
from src.app.inference import CNN_NAME, ML_NAME, analyze, load_bundle  # noqa: E402
from src.data.paths import load_image_rgb  # noqa: E402

FIELDS = ["archivo", "respuesta", "clase_probable", "confianza", "fruta", "tamano",
          "diametro_norm", "diametro_cm", "revisar", "milisegundos"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path, default=Path("resultados.csv"))
    ap.add_argument("--model", choices=["ml", "cnn"], default="ml")
    ap.add_argument("--fruit")
    a = ap.parse_args()
    bundle = load_bundle()
    name = CNN_NAME if a.model == "cnn" else ML_NAME
    if a.model == "cnn" and bundle.cnn is None:
        sys.exit("No hay modelo CNN guardado.")
    temperature, threshold = bundle.calib[name]
    files = sorted(p for p in a.folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    with a.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        for p in files:
            img = load_image_rgb(p.resolve())
            if img is None:
                w.writerow({"archivo": p.name, "respuesta": "ilegible", "revisar": True})
                continue
            r = analyze(img, name, bundle.ml, bundle.cnn, bundle.thresholds, threshold,
                        temperature, fruit=a.fruit, **bundle.options())
            w.writerow({"archivo": p.name, "respuesta": r.quality, "clase_probable": r.top_class,
                        "confianza": f"{r.confidence:.3f}", "fruta": r.fruit or "", "tamano": r.size,
                        "diametro_norm": f"{r.diameter_norm:.3f}",
                        "diametro_cm": "" if r.diameter_cm is None else f"{r.diameter_cm:.1f}",
                        "revisar": r.needs_review, "milisegundos": f"{r.inference_ms:.0f}"})
    print(f"{len(files)} imágenes -> {a.out}")


if __name__ == "__main__":
    main()
