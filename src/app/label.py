"""
Etiquetado ciego de calidad y tamaño
====================================
    streamlit run src/app/label.py

Cada anotador etiqueta las mismas fotos sin ver la carpeta de origen ni las
respuestas de otros. Guarda en `data/annotations/etiquetas_<nombre>.csv` y
compara dos anotadores con el kappa de Cohen.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st
from sklearn.metrics import cohen_kappa_score

from src.config import DATA_DIR, QUALITY_CLASSES, SEED, SIZE_CLASSES
from src.data.paths import load_image_rgb

ANNOTATIONS = DATA_DIR / "annotations"
PER_CELL = 25


def sample_to_label(labels: pd.DataFrame, per_cell: int = PER_CELL) -> pd.DataFrame:
    """Muestra estratificada por calidad y fuente, en orden aleatorio."""
    parts = [g.sample(min(len(g), per_cell), random_state=SEED)
             for _, g in labels.groupby(["quality", "source"])]
    return pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)


def agreement(a: pd.DataFrame, b: pd.DataFrame, column: str, order: list[str]) -> tuple[int, float]:
    m = a.merge(b, on="path", suffixes=("_a", "_b"))
    if len(m) < 2:
        return len(m), float("nan")
    return len(m), float(cohen_kappa_score(m[f"{column}_a"], m[f"{column}_b"],
                                           labels=order, weights="quadratic"))


def main() -> None:
    st.title("Etiquetado ciego")
    test = DATA_DIR / "processed" / "manifest_test.csv"     # permite comparar con el modelo
    sample = sample_to_label(pd.read_csv(test if test.exists() else ANNOTATIONS / "labels.csv"))
    who = st.text_input("Nombre del anotador (sin espacios)").strip()
    if not who.isalnum():
        st.stop()
    path = ANNOTATIONS / f"etiquetas_{who}.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["path", "calidad", "tamano"])
    pending = sample[~sample["path"].isin(done["path"])]
    st.progress(len(done) / max(len(sample), 1), text=f"{len(done)} de {len(sample)}")
    if len(pending):
        row = pending.iloc[0]
        image = load_image_rgb(row["path"])
        if image is None:
            st.error(f"No se puede abrir {row['path']}")
        else:
            st.image(image, width=420)
        quality = st.radio("Calidad", QUALITY_CLASSES, index=None, key=f"q{len(done)}")
        size = st.radio("Tamaño", SIZE_CLASSES, index=None, key=f"s{len(done)}")
        if st.button("Guardar", disabled=quality is None or size is None):
            done.loc[len(done)] = [row["path"], quality, size]
            done.to_csv(path, index=False)
            st.rerun()
    if len(pending):          # el acuerdo revelaría las respuestas de otros
        return
    others = [p for p in ANNOTATIONS.glob("etiquetas_*.csv") if p != path]
    for other in others:
        b = pd.read_csv(other)
        for column, order in (("calidad", QUALITY_CLASSES), ("tamano", SIZE_CLASSES)):
            n, k = agreement(done, b, column, order)
            st.write(f"{column} frente a {other.stem[10:]}: n={n}, kappa cuadrático={k:.3f}")


if __name__ == "__main__":
    main()
