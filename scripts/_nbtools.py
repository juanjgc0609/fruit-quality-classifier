"""Utilidades comunes para generar (y opcionalmente ejecutar) los notebooks.

Variables de entorno:
  FRUIT_EXECUTE=1   ejecuta el notebook al generarlo (por defecto NO: se entrega
                    sin ejecutar para correrlo con los datos reales).
  FRUIT_SMOKE=1     reduce rejillas, épocas y muestras (solo para pruebas de humo
                    con el dataset sintético; los notebooks lo leen al ejecutarse).
  FRUIT_KERNEL      nombre del kernel de Jupyter (por defecto 'fruit-quality').
"""
from __future__ import annotations

import os
from pathlib import Path

import nbformat as nbf
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
KERNEL = os.environ.get("FRUIT_KERNEL", "fruit-quality")

BOOT = r'''import sys, os, pathlib, warnings
warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = pathlib.Path.cwd()
while not (ROOT / "src").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
SMOKE = os.environ.get("FRUIT_SMOKE") == "1"   # solo para pruebas de humo con datos sintéticos
if SMOKE:
    print("MODO HUMO: configuración reducida; las cifras NO son resultados.")
'''


class NB:
    def __init__(self):
        self.cells = []

    def md(self, s: str):
        self.cells.append(new_markdown_cell(s.strip("\n")))

    def code(self, s: str):
        self.cells.append(new_code_cell(s.strip("\n")))

    def write(self, out: Path, timeout: int = 7200):
        nb = new_notebook(cells=self.cells)
        nb.metadata.kernelspec = {"display_name": "Python (fruit-quality)",
                                  "language": "python", "name": KERNEL}
        out.parent.mkdir(parents=True, exist_ok=True)
        if os.environ.get("FRUIT_EXECUTE") == "1":
            from nbconvert.preprocessors import ExecutePreprocessor
            ExecutePreprocessor(timeout=timeout, kernel_name=KERNEL).preprocess(
                nb, {"metadata": {"path": str(out.parent)}})
        nbf.write(nb, str(out))
        print("OK ->", out, "(ejecutado)" if os.environ.get("FRUIT_EXECUTE") == "1" else "(sin ejecutar)")
