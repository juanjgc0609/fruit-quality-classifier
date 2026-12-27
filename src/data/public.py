"""
Conjuntos públicos adicionales
==============================
Cada conjunto se descomprime en `data/public/<nombre>/`. La fruta y la calidad se
leen de los nombres de las carpetas (inglés o español) y el nombre del conjunto queda
como `source`, de modo que los topes por fuente y la evaluación dejando una fuente
fuera lo tratan igual que a los demás.

Las especies ajenas al proyecto sirven para enseñar y medir "no reconocida"
(`scan_unknown`). Las copias aumentadas no se usan: repiten fotos que ya están.

Las carpetas que no se pueden interpretar se informan y no se usan: no se adivina una
etiqueta.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd

from src.config import SEED
from src.data.identity import capture_day, is_augmented
from src.data.io import IMAGE_EXTS

FRUITS = {
    "Apple": ("apple", "manzana"), "Banana": ("banana", "banano", "platano"),
    "Guava": ("guava", "guayaba"), "Lime": ("lime",), "Orange": ("orange", "naranja"),
    "Pomegranate": ("pomegranate", "granada"),
}
# Otras especies: su presencia impide asignar una de las seis (p. ej. "pineapple").
OTHER = ("lemon", "limon", "mango", "tomato", "tomate", "potato", "papa", "pineapple", "pina", "grape", "papaya",
         "pear", "pera", "peach", "strawberry", "cucumber", "carrot", "okra", "gourd", "capsicum",
         "custard", "rose", "wood", "eggplant", "bittermelon", "melon")
# Especies ajenas reservadas para medir el rechazo; las demás lo enseñan.
UNKNOWN_TEST = ("tomato", "cucumber", "lemon", "mango", "pear", "peach")
UNKNOWN_PER_SPECIES = 120
# El orden importa: "semi fresh" y "unripe" antes que "fresh" y "ripe".
QUALITY = [
    ("Estándar", ("semifresh", "semirotten", "regular", "medium", "mild", "average", "media")),
    ("Descarte", ("rotten", "bad", "stale", "damaged", "spoiled", "defective", "mala", "podrida", "descarte")),
    ("Premium", ("fresh", "good", "healthy", "premium", "buena")),
]
# Madurez no es calidad: estas palabras no se convierten en una clase.
AMBIGUOUS = ("mixed", "ripe", "unripe", "overripe", "raw")
EXCLUDED_DIRS = ("mask", "augment", "rotated", "annotation")


def _words(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text).lower()
    text = re.sub(r"semi[\s_-]+(fresh|rotten)", r"semi\1", text)
    return re.findall(r"[a-z]+", text)


def _has(words: list[str], options, prefix: bool = False) -> bool:
    """`prefix` acepta uniones frecuentes en estas carpetas, como `freshapples`."""
    forms = {o + s for o in options for s in ("", "s", "es")}
    return any(w in forms or (prefix and any(w.startswith(o) for o in options)) for w in words)


def parse_label(relative: Path) -> tuple[str, str] | None:
    """(fruta, calidad) según las carpetas, de la más interna a la más externa."""
    fruit = quality = None
    for part in reversed(relative.parts[:-1]):
        words = []
        for w in _words(part):                       # "freshapples" -> "fresh", "apples"
            for _, options in QUALITY:
                match = next((o for o in options if w.startswith(o) and len(w) > len(o) + 2), None)
                if match:
                    words += [match, w[len(match):]]
                    break
            else:
                words.append(w)
        if any(w.startswith(EXCLUDED_DIRS) for w in words):
            return None
        if fruit is None:
            if _has(words, OTHER):
                return None
            fruit = next((f for f, names in FRUITS.items() if _has(words, names)), None)
        if quality is None:
            if _has(words, AMBIGUOUS):
                return None
            quality = next((q for q, names in QUALITY if _has(words, names)), None)
    return (fruit, quality) if fruit and quality else None


def scan_public(base: Path, root: Path) -> pd.DataFrame:
    """Filas [path, quality, fruit, source, abs_path] de todos los conjuntos."""
    rows, skipped, copies = [], {}, 0
    for dataset in sorted(p for p in base.glob("*") if p.is_dir()) if base.exists() else []:
        for img in sorted(dataset.rglob("*")):
            if img.suffix.lower() not in IMAGE_EXTS:
                continue
            relative = img.relative_to(dataset)
            if is_augmented(img):
                copies += 1
                continue
            label = parse_label(relative)
            if label is None:
                key = f"{dataset.name}/{relative.parent.as_posix()}"
                skipped[key] = skipped.get(key, 0) + 1
                continue
            rows.append({"path": str(img.relative_to(root)), "quality": label[1], "fruit": label[0],
                         "source": dataset.name, "abs_path": img.resolve()})
    if copies:
        print(f"[public] copias aumentadas, no se usan: {copies}")
    for folder, n in skipped.items():
        use = "especie ajena, solo para el rechazo" if unknown_species(Path(folder) / "x") else "sin etiqueta utilizable, no se usa"
        print(f"[public] {use}: {folder} ({n})")
    return pd.DataFrame(rows, columns=["path", "quality", "fruit", "source", "abs_path"])


def unknown_species(relative: Path) -> str | None:
    """Especie ajena que nombran las carpetas, si no nombran ninguna del proyecto."""
    words = [w for part in relative.parts[:-1] for w in _words(part)]
    if any(w.startswith(EXCLUDED_DIRS) for w in words):
        return None
    return next((o for o in OTHER if _has(words, (o,))), None)


def scan_unknown(base: Path, root: Path, limit: int = UNKNOWN_PER_SPECIES) -> pd.DataFrame:
    """Filas [path, species, part] de especies ajenas; `limit` por especie, repartidas
    entre carpetas y días para no llenar el cupo con una sola fruta."""
    rows = []
    for dataset in sorted(p for p in base.glob("*") if p.is_dir()) if base.exists() else []:
        for img in sorted(dataset.rglob("*")):
            if img.suffix.lower() not in IMAGE_EXTS or is_augmented(img):
                continue
            species = unknown_species(img.relative_to(dataset))
            if species:
                rows.append({"path": str(img.relative_to(root)), "species": species,
                             "part": "test" if species in UNKNOWN_TEST else "train",
                             "session": f"{img.parent.name}|{capture_day(img)}"})
    df = pd.DataFrame(rows, columns=["path", "species", "part", "session"])
    df = df.sample(frac=1, random_state=SEED)
    df["turn"] = df.groupby(["species", "session"]).cumcount()
    df = df.sort_values("turn", kind="stable").groupby("species").head(limit)
    return df.sort_values(["species", "path"])[["path", "species", "part"]].reset_index(drop=True)


def clean_unknown(base: Path, root: Path, report: Path) -> pd.DataFrame:
    """`scan_unknown` con la fruta aislada (`abs_path`). La fruta conocida se ve sobre blanco:
    con el fondo original, el modelo rechazaría por la tela y no por la especie."""
    df = scan_unknown(base, root)
    if df.empty or not report.exists():
        return df.iloc[:0].assign(abs_path=None)
    table = pd.read_csv(report).drop_duplicates("source", keep="last").set_index("source")
    keys = df["path"].str.replace("\\", "/", regex=False)
    ok = keys.isin(table.index[table["ok"] == 1])
    df = df[ok].reset_index(drop=True)
    return df.assign(abs_path=[root / table.at[k, "clean"] for k in keys[ok]])
