"""
FruitVision — Fase 6: Despliegue (interfaz gráfica)
===================================================
App web (Streamlit) que clasifica la **calidad** de una fruta y estima su
**tamaño** a partir de una imagen subida o capturada con la cámara.

Conecta los modelos entrenados en la Fase 4:
  - Calidad: XGBoost (HOG+color) ó red neuronal convolucional  (elegible en la barra lateral)
  - Tamaño:  segmentación (diámetro normalizado) + umbrales aprendidos en train

Uso:
    conda activate fruit-quality
    streamlit run src/app/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

#  Bootstrap: raíz del repo en el path para importar `src`
ROOT = Path(__file__).resolve()
while not (ROOT / "src").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

import csv
from datetime import datetime

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

try:                                   # fotos HEIC de iPhone, si está instalado
    from pillow_heif import register_heif_opener
    register_heif_opener()
    EXTRA_TYPES = ["heic", "heif"]
except ImportError:
    EXTRA_TYPES = []

from src.app.inference import CNN_NAME, ML_NAME, UNSURE, analyze, analyze_many, draw_bbox, load_bundle
from src.config import DATA_DIR, QUALITY_CLASSES
from src.models.scale import detect_coin, diameter_from_coin, focal_px

#  Configuración de la página
st.set_page_config(page_title="FruitVision", page_icon="🍎", layout="wide")

CORRECTIONS = DATA_DIR / "annotations" / "correcciones.csv"
AUTO = "Reconocer automáticamente"
QUALITY_ICON = {"Premium": "🟢", "Estándar": "🟡", "Descarte": "🔴", UNSURE: "⚪"}
RECOMMENDATION = {
    "Premium": ("success", "✅ Apto para venta directa (primera calidad)."),
    "Estándar": ("warning", "⚠️ Apto con descuento o para procesamiento."),
    "Descarte": ("error", "❌ No apto para consumo directo."),
    UNSURE: ("info", "🔎 Confianza baja: el sistema no decide. Requiere revisión humana."),
}


#  Carga de modelos (cacheada)
@st.cache_resource
def load_models():
    """Carga modelos, umbrales, calibración y configuración una sola vez."""
    return load_bundle()


def log_correction(result, model_name: str, correct: str) -> None:
    """Guarda la corrección del operario, sin la imagen ni datos personales."""
    new = not CORRECTIONS.exists()
    with CORRECTIONS.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["fecha", "modelo", "fruta", "prediccion", "confianza", "correcta"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), model_name, result.fruit or "",
                    result.top_class, f"{result.confidence:.3f}", correct])


#  Interfaz
def show_many(image_rgb, model_name, bundle, min_conf, temperature, fruit_choice, compare):
    results = analyze_many(image_rgb, model_name, bundle.ml, bundle.cnn, bundle.thresholds,
                           min_confidence=min_conf, temperature=temperature,
                           fruit=None if fruit_choice == AUTO else fruit_choice,
                           compare=compare, **bundle.options())
    if not results:
        st.info("No se separó ninguna fruta del fondo. Repita la foto.")
        return
    vis = image_rgb
    for inst, _ in results:
        vis = draw_bbox(vis, inst["bbox"])
    st.image(vis, caption=f"{len(results)} frutas detectadas", use_container_width=True)
    st.table([{"n.º": i + 1, "fruta": r.fruit or "no reconocida", "calidad": "sin evaluar" if r.fruit_unknown else r.quality,
               "confianza": f"{r.confidence:.0%}", "tamaño": r.size}
              for i, (_, r) in enumerate(results)])


def main():
    st.title("🍎 FruitVision — Clasificación de Calidad de Frutas")
    st.caption("Fase 6 (Despliegue) · Algoritmos y Programación III · Universidad Icesi")

    try:
        bundle = load_models()
    except FileNotFoundError:
        st.error("No se encontraron los modelos en `models/saved/`. "
                 "Ejecuta primero las Fases 3 y 4 (notebooks).")
        st.stop()

    # Barra lateral
    with st.sidebar:
        st.header("⚙️ Configuración")
        model_options = [ML_NAME]
        if bundle.cnn is not None:
            model_options.append(CNN_NAME)
        model_name = st.radio("Modelo de calidad", model_options)
        mode = st.radio("Entrada", ["📁 Subir imagen", "📷 Cámara"])
        temperature, default_thr = bundle.calib[model_name]
        min_conf = st.slider("Confianza mínima para decidir", 0.34, 0.99,
                             float(min(max(default_thr, 0.34), 0.99)), 0.01,
                             key=f"thr_{model_name}",
                             help="Por debajo de este valor el sistema responde 'No seguro'.")
        known = sorted(bundle.thresholds_by_fruit or {})
        fruit_choice = st.selectbox("Fruta", [AUTO] + known) if known else AUTO
        compare = st.checkbox("Pedir revisión si los dos modelos discrepan",
                              value=bundle.cnn is not None, disabled=bundle.cnn is None)
        several = st.checkbox("Varias frutas en la foto")
        coin_cm = st.number_input("Diámetro de una moneda junto a la fruta (cm, 0 = no hay)",
                                  0.0, 5.0, 0.0, 0.01)
        st.markdown("---")
        st.markdown("**Clases de calidad**")
        for q in QUALITY_CLASSES:
            st.markdown(f"{QUALITY_ICON[q]} {q}")
        st.caption("Tamaño = diámetro de la fruta relativo al encuadre "
                   "(fracción de la imagen), no diámetro físico.")

    # Entrada de imagen
    image = None
    if mode == "📁 Subir imagen":
        up = st.file_uploader("Carga una foto de una fruta (fondo simple)",
                              type=["jpg", "jpeg", "png"] + EXTRA_TYPES)
        if up:
            image = Image.open(up)
    else:
        cam = st.camera_input("Toma una foto con la cámara")
        if cam:
            image = Image.open(cam)

    if image is None:
        st.info("Sube una imagen o toma una foto para ver la predicción.")
        return

    focal35 = image.getexif().get_ifd(0x8769).get(0xA405)     # FocalLengthIn35mmFilm
    image_rgb = np.array(ImageOps.exif_transpose(image).convert("RGB"))
    if several:
        show_many(image_rgb, model_name, bundle, min_conf, temperature, fruit_choice, compare)
        return
    with st.spinner("Analizando…"):
        r = analyze(image_rgb, model_name, bundle.ml, bundle.cnn, bundle.thresholds, min_conf,
                    temperature, fruit=None if fruit_choice == AUTO else fruit_choice,
                    compare=compare, **bundle.options())

    if coin_cm > 0:
        r.diameter_cm = None        # con moneda no se mezcla la calibración fija
    if coin_cm > 0 and not r.no_fruit:
        coin_px = detect_coin(image_rgb, r.bbox)
        if coin_px is None:
            st.info("No se encontró la moneda; el tamaño queda relativo al encuadre.")
        else:
            f_px = focal_px(focal35, *image_rgb.shape[:2]) if focal35 else None
            fruit_px = r.diameter_norm * float(np.hypot(*image_rgb.shape[:2]))
            r.diameter_cm = diameter_from_coin(fruit_px, coin_px, coin_cm, f_px)

    col1, col2 = st.columns(2)
    with col1:
        st.image(draw_bbox(image_rgb, r.bbox), caption="Fruta detectada (bounding box)",
                 use_container_width=True)
    with col2:
        st.subheader("Resultados")
        if r.fruit_unknown:
            st.markdown("### ❔ Fruta no reconocida")
            st.info("No coincide con las frutas que conoce el sistema, así que no se informa su calidad. "
                    "Si es una de ellas, elíjala en la barra lateral.")
            return
        st.markdown(f"### {QUALITY_ICON[r.quality]} Calidad: **{r.quality}**")
        st.progress(min(r.confidence, 1.0), text=f"Confianza: {r.confidence:.1%} "
                    f"(clase más probable: {r.top_class})")
        if r.fruit:
            st.markdown(f"**Fruta:** {r.fruit}")
        st.markdown(f"### 📏 Tamaño: **{r.size}**")
        if r.diameter_cm is not None:
            st.markdown(f"Diámetro aproximado: **{r.diameter_cm:.1f} cm** "
                        + ("(por la moneda; foto tomada desde arriba)" if coin_cm > 0
                           else "(válido solo a la distancia de calibración)"))
        st.caption(f"Diámetro normalizado = {r.diameter_norm:.3f} (diámetro equivalente / diagonal)")
        if r.no_fruit:
            st.info("No se detecta una fruta separable del fondo. Repita la foto.")
        if r.missing:
            st.info("El sistema aprendió con muy pocas frutas de esta variedad en estado "
                    + " y ".join(r.missing) + ". Tome el resultado solo como orientación.")
        if r.disagreement:
            st.info("Los dos modelos no coinciden.")
        if not r.no_fruit and r.cautious_class != r.top_class:
            st.info(f"Por el costo de equivocarse, conviene tratarla como **{r.cautious_class}**.")
        kind, msg = RECOMMENDATION[r.quality]
        getattr(st, kind)(msg)
        with st.expander("Detalle de probabilidades por clase"):
            for q, p in zip(QUALITY_CLASSES, r.proba):
                st.write(f"{QUALITY_ICON[q]} {q}: {p:.1%}")

    with st.expander("Corregir el resultado"):
        correct = st.selectbox("Clase correcta", QUALITY_CLASSES,
                               index=QUALITY_CLASSES.index(r.top_class))
        if st.button("Registrar corrección"):
            log_correction(r, model_name, correct)
            st.success("Corrección registrada (no se guarda la imagen).")

    st.markdown("---")
    st.caption(f"Modelo: {model_name} · tiempo de análisis: {r.inference_ms:.0f} ms · "
               "Tamaño por segmentación (OpenCV).")
    st.warning("Herramienta de **apoyo** a la decisión: no sustituye la inspección humana, "
               "sobre todo ante un posible Descarte. La imagen se procesa en memoria y no se almacena.")


if __name__ == "__main__":
    main()
