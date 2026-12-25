"""
Descarga Fruits-360 y prepara las frutas ajenas al proyecto en data/external_unknown/.

    python scripts/get_unknown_fruits.py [archivo.zip]

`train/` enseña la clase "otra"; `test/` contiene especies que nunca se usan para
entrenar y mide el rechazo. `conocidas_train/` y `conocidas_test/` son frutas del
proyecto fotografiadas por Fruits-360, con variedades distintas en cada una: evitan que el
modelo rechace una manzana solo por venir de otra cámara. Las manzanas verdes y amarillas
son manzanas: FruitNet las incluye.

Fruits-360, Mihai Oltean, 2017-, CC BY-SA 4.0. https://github.com/fruits-360
"""
from __future__ import annotations

import random
import re
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DATA_DIR, SEED  # noqa: E402

URL = "https://codeload.github.com/fruits-360/fruits-360-100x100/zip/refs/heads/main"
KNOWN = {"Banana": r"banana (\d|lady)", "Orange": r"orange \d+$", "Lime": r"limes", "Guava": r"guava",
         "Pomegranate": r"pomegranate", "Apple": r"apple (red|braeburn|crimson|pink|golden|granny)"}
# Variedades conocidas que se reservan para medir.
KNOWN_TEST = r"apple (granny|pink)|banana (3|lady)|orange [35]$"
TEST_SPECIES = {"lemon", "pear", "tomato", "mango", "peach", "kiwi", "avocado", "cucumber"}
PER_CLASS = 40


def destination(name: str) -> str | None:
    low = name.lower()
    for fruit, pattern in KNOWN.items():
        if re.match(pattern, low):
            return f"conocidas_{'test' if re.match(KNOWN_TEST, low) else 'train'}/{fruit}"
    if low.startswith("apple"):          # variedades numeradas, de color no documentado
        return None
    return "test" if low.split()[0] in TEST_SPECIES else "train"


def main() -> None:
    out = DATA_DIR / "external_unknown"
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tmp) / "fruits360.zip"
        if len(sys.argv) < 2:
            print("Descargando Fruits-360 (unos 870 MB)...")
            urllib.request.urlretrieve(URL, source)
        with zipfile.ZipFile(source) as z:
            classes: dict[str, list[str]] = {}
            for name in z.namelist():
                parts = name.split("/")
                if len(parts) == 4 and parts[1] == "Training" and parts[3].lower().endswith(".jpg"):
                    classes.setdefault(parts[2], []).append(name)
            rng, count = random.Random(SEED), {}
            for cls, names in sorted(classes.items()):
                dest = destination(cls)
                if dest is None:
                    continue
                folder = out / dest / cls
                folder.mkdir(parents=True, exist_ok=True)
                for name in rng.sample(sorted(names), min(PER_CLASS, len(names))):
                    with z.open(name) as src, open(folder / Path(name).name, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                count[dest.split("/")[0]] = count.get(dest.split("/")[0], 0) + min(PER_CLASS, len(names))
    print("Imágenes por carpeta:", count)


if __name__ == "__main__":
    main()
