"""
Ejecuta las fases 2 a 6 en orden, con los datos de data/external y data/raw.

    python scripts/run_all.py            # ejecuta y guarda las salidas en cada notebook
    python scripts/run_all.py --no-exec  # solo regenera los notebooks, sin ejecutarlos
    python scripts/run_all.py --from ml  # reanuda desde una fase (eda, prep, ml, cnn, eval, deploy)

Genera los notebooks a partir de scripts/build_*_nb.py, así que los cambios de
código deben hacerse en esos archivos.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLEAN_REPORT = HERE.parent / "data" / "clean" / "report.csv"
STEPS = ["eda", "prep", "ml", "cnn", "eval", "deploy"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-exec", action="store_true")
    ap.add_argument("--raw-images", action="store_true",
                    help="usa las fotos originales, con mano y fondo, sin pasar por clean_images.py")
    ap.add_argument("--from", dest="start", choices=STEPS, default=STEPS[0])
    a = ap.parse_args()
    if not (a.no_exec or a.raw_images or CLEAN_REPORT.exists()):
        sys.exit("Falta data/clean/report.csv. Ejecute antes: python scripts/clean_images.py")
    env = dict(os.environ)
    if not a.no_exec:
        env["FRUIT_EXECUTE"] = "1"
        kernel = env.get("FRUIT_KERNEL", "fruit-quality")
        subprocess.run([sys.executable, "-m", "ipykernel", "install", "--user", "--name", kernel], check=True)
    for step in STEPS[STEPS.index(a.start):]:
        t0 = time.time()
        print(f"\n=== {step} ===", flush=True)
        subprocess.run([sys.executable, str(HERE / f"build_{step}_nb.py")], check=True, env=env)
        print(f"{step}: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
