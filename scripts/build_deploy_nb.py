"""Genera notebooks/6_deployment/deployment.ipynb (FRUIT_EXECUTE=1 para ejecutarlo)."""
from _nbtools import BOOT, NB, ROOT

OUT = ROOT / "notebooks/6_deployment/deployment.ipynb"
nb = NB()

nb.md(r"""# Fase 6 — Despliegue
**Proyecto:** FruitVision — Clasificación de calidad y tamaño de frutas

---
Verifica que lo que se entrega funciona como lo usa la aplicación (`src/app/app.py`):
artefactos presentes, inferencia de extremo a extremo con calibración y abstención,
casos límite, latencia y tamaño de los modelos.

**Ejecutar la aplicación:** `streamlit run src/app/app.py`""")

nb.code(BOOT + r'''
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import json, joblib
import numpy as np, pandas as pd
from src.config import MODELS_DIR, FIGURES_DIR, TARGETS
from src.data.preprocessing import load_manifest, load_size_thresholds
from src.data.paths import load_image_rgb
from src.app.inference import analyze, ML_NAME, CNN_NAME
from src.models.profiling import latency_ms''')

nb.md("## 1. Artefactos")
nb.code(r'''needed = ['best_quality_ml.pkl', 'inference_config.json', 'cnn_quality.keras', 'cnn_inference.json']
rows = [{'archivo': f, 'existe': (MODELS_DIR / f).exists(),
         'MB': round((MODELS_DIR / f).stat().st_size / 1e6, 2) if (MODELS_DIR / f).exists() else None} for f in needed]
print(pd.DataFrame(rows).to_string(index=False))
assert (MODELS_DIR / 'best_quality_ml.pkl').exists(), "Ejecute la Fase 4 antes."''')

nb.md("## 2. Inferencia de extremo a extremo (como la aplicación)")
nb.code(r'''ml = joblib.load(MODELS_DIR / 'best_quality_ml.pkl')
cfg = json.load(open(MODELS_DIR / 'inference_config.json'))
thr_size = load_size_thresholds()
models = {ML_NAME: (None, cfg['temperature'], cfg['threshold'])}
if (MODELS_DIR / 'cnn_quality.keras').exists():
    import tensorflow as tf
    c = json.load(open(MODELS_DIR / 'cnn_inference.json'))
    models[CNN_NAME] = (tf.keras.models.load_model(MODELS_DIR / 'cnn_quality.keras'), c['temperature'], c['threshold'])
te = load_manifest('test')
demo = te.groupby('quality', group_keys=False).head(2)
for name, (cnn, T, t) in models.items():
    print(f"\n{name} (T={T:.2f}, umbral={t:.2f})")
    for _, r in demo.iterrows():
        a = analyze(load_image_rgb(r['abs_path']), name, ml, cnn, thr_size, t, T)
        print(f"  real={r['quality']:9s} | respuesta={a.quality:9s} | confianza={a.confidence:.2f} | tamaño={a.size:8s} | {a.inference_ms:.0f} ms")''')

nb.md(r"""## 3. Casos límite
Entradas fuera de lo esperado. El sistema no tiene un detector de "esto no es una
fruta": la abstención por confianza **no garantiza** rechazarlas, y eso debe decirse.""")
nb.code(r'''rng = np.random.default_rng(0)
cases = {'imagen blanca': np.full((240, 320, 3), 255, np.uint8),
         'imagen negra': np.zeros((240, 320, 3), np.uint8),
         'ruido aleatorio': rng.integers(0, 256, (240, 320, 3), dtype=np.uint8),
         'imagen diminuta': np.full((16, 16, 3), 128, np.uint8)}
rows = []
for case, img in cases.items():
    for name, (cnn, T, t) in models.items():
        a = analyze(img, name, ml, cnn, thr_size, t, T)
        rows.append({'caso': case, 'modelo': name, 'respuesta': a.quality, 'confianza': round(a.confidence, 2)})
edge = pd.DataFrame(rows); print(edge.to_string(index=False))''')

nb.md("## 4. Latencia y criterio de aceptación")
nb.code(r'''imgs = [load_image_rgb(p) for p in te['abs_path'].head(20 if SMOKE else 100)]
for name, (cnn, T, t) in models.items():
    lat = latency_ms(lambda im: analyze(im, name, ml, cnn, thr_size, t, T), [(i,) for i in imgs])
    ok = lat['median_ms'] < TARGETS['latency_ms']
    print(f"{name}: mediana {lat['median_ms']:.0f} ms | p95 {lat['p95_ms']:.0f} ms | objetivo < {TARGETS['latency_ms']:.0f} ms: {'cumple' if ok else 'NO cumple'}")''')

nb.md(r"""## 5. Plan de operación
| Aspecto | Medida |
|---|---|
| Decisión | El sistema apoya; todo "No seguro" y todo Descarte los confirma una persona |
| Privacidad | La imagen se procesa en memoria y no se almacena |
| Monitoreo | Registrar (sin imágenes) la tasa de "No seguro" y las correcciones del operario |
| Reentrenamiento | Cuando cambien especie, cámara o iluminación, o suba la tasa de "No seguro" |
| Reversión | Conservar la versión anterior de los modelos y su `inference_config.json` |""")

nb.write(OUT)
