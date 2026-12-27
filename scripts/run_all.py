"""
Ejecuta las fases 2 a 6 en orden, con los datos de data/external, data/raw y data/public.

    python scripts/run_all.py            # ejecuta y guarda las salidas en cada notebook
    python scripts/run_all.py --clean    # antes aísla la fruta en las imágenes nuevas
    python scripts/run_all.py --no-exec  # solo regenera los notebooks, sin ejecutarlos
    python scripts/run_all.py --from ml  # reanuda desde una fase (eda, prep, ml, cnn, eval, deploy)

Genera los notebooks a partir de scripts/build_*_nb.py, así que los cambios de
código deben hacerse en esos archivos. La salida queda también en reports/run.log.
En Windows, `ejecutar_todo.bat` hace lo mismo con doble clic.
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
LOG = HERE.parent / "reports" / "run.log"
STEPS = ["eda", "prep", "ml", "cnn", "eval", "deploy"]


def say(text: str) -> None:
    print(text, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(text + "\n")


def run(command: list[str], env: dict) -> None:
    """Muestra la salida en pantalla y la copia al registro; se detiene si hay un error."""
    process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding="utf-8", errors="replace")
    for line in process.stdout:
        say(line.rstrip())
    if process.wait():
        say(f"ERROR en {' '.join(command[1:])} (código {process.returncode})")
        sys.exit(process.returncode)


def keep_awake() -> None:
    """Evita la suspensión automática en Windows mientras vive este proceso."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-exec", action="store_true")
    ap.add_argument("--clean", action="store_true", help="ejecuta antes clean_images.py (solo lo que falte)")
    ap.add_argument("--raw-images", action="store_true",
                    help="usa las fotos originales, con mano y fondo, sin pasar por clean_images.py")
    ap.add_argument("--from", dest="start", choices=STEPS, default=STEPS[0])
    a = ap.parse_args()
    env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    LOG.write_text(f"Inicio: {time.strftime('%Y-%m-%d %H:%M')}\n", encoding="utf-8")
    keep_awake()
    if a.clean:
        say("\n=== clean ===")
        run([sys.executable, str(HERE / "clean_images.py")], env)
    if not (a.no_exec or a.raw_images or CLEAN_REPORT.exists()):
        sys.exit("Falta data/clean/report.csv. Ejecute: python scripts/run_all.py --clean")
    if not a.no_exec:
        env["FRUIT_EXECUTE"] = "1"
        kernel = env.get("FRUIT_KERNEL", "fruit-quality")
        run([sys.executable, "-m", "ipykernel", "install", "--user", "--name", kernel], env)
    for step in STEPS[STEPS.index(a.start):]:
        t0 = time.time()
        say(f"\n=== {step} === {time.strftime('%H:%M')}")
        run([sys.executable, str(HERE / f"build_{step}_nb.py")], env)
        say(f"{step}: {(time.time() - t0) / 60:.1f} min")
    say("\nTERMINADO")


if __name__ == "__main__":
    main()
