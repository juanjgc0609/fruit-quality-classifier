"""Genera notebooks/4_modeling/cnn.ipynb (FRUIT_EXECUTE=1 para ejecutarlo)."""
from _nbtools import BOOT, NB, ROOT

OUT = ROOT / "notebooks/4_modeling/cnn.ipynb"
nb = NB()

nb.md(r"""# Fase 4 (parte B) — CNN desde cero
**Proyecto:** FruitVision — Clasificación de calidad y tamaño de frutas

---
Modelo de aprendizaje profundo entrenado **desde cero**: tres bloques
Conv–BatchNorm–MaxPool, pooling global, capa densa y Dropout, con aumento de datos,
`class_weight` balanceado y callbacks. No se usa *transfer learning* (decisión de
alcance: el enunciado pide un modelo de DL y se prioriza un modelo liviano sin GPU;
queda como trabajo futuro).

**Reglas de este notebook (corrigen la versión original):**
1. La variante de datos (con o sin recortes de Mixed) se elige por la **pérdida/F1 de validación**, no por el test.
2. El test se evalúa **una sola vez** y las probabilidades se guardan para la Fase 5.
3. Se reportan las **semillas** usadas; con `N_SEEDS > 1` se mide la variabilidad entre entrenamientos.
4. Se miden tiempo de entrenamiento, parámetros y latencia de inferencia del modelo real.""")

nb.code(BOOT + r'''
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import json, time
import numpy as np, pandas as pd, cv2
import matplotlib.pyplot as plt, seaborn as sns
sns.set_theme(style="whitegrid")
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score
from src.config import QUALITY_CLASSES, CNN_IMG_SIZE, MODELS_DIR, FIGURES_DIR, SEED
from src.data.preprocessing import load_manifest
from src.data.paths import load_image_rgb
from src.data.views import apply_view
from src.models import calibration as cal
from src.models.profiling import latency_ms, energy_kwh

N_SEEDS = 1 if SMOKE else int(os.environ.get('FRUIT_SEEDS', '2'))   # media ± desviación entre semillas
MAX_EPOCHS = 3 if SMOKE else 40
SEEDS = [SEED + 1000 * k for k in range(N_SEEDS)]
TIMES = {}
print("TF", tf.__version__, "| img", CNN_IMG_SIZE, "| semillas", SEEDS)''')

nb.md("## 1. Imágenes en memoria (alineadas con los manifests)")
nb.code(r'''def load_df(m, view='full', size=CNN_IMG_SIZE):
    X = np.zeros((len(m), *size, 3), np.float32); keep = np.ones(len(m), bool)
    for i, p in enumerate(m['abs_path']):
        im = load_image_rgb(p)
        if im is None: keep[i] = False; continue
        X[i] = cv2.resize(apply_view(im, view), size).astype(np.float32) / 255.0
    return X[keep], m['quality_idx'].values[keep], m[keep].reset_index(drop=True)

m_tr = load_manifest('train'); is_mix = (m_tr['source'] == 'mixed_seg').values
Xtr, ytr, m_tr = load_df(m_tr); is_mix = (m_tr['source'] == 'mixed_seg').values
Xva, yva, m_va = load_df(load_manifest('val'))
Xte, yte, m_te = load_df(load_manifest('test'))
print(f"train={len(Xtr)} (mixed_seg={is_mix.sum()}) | val={len(Xva)} | test={len(Xte)}")''')

nb.md("## 2. Arquitectura")
nb.code(r'''def build_cnn(augment=True, head='gap'):
    # El aumento no toca el tono: el color es la señal de calidad.
    aug = [models.Sequential([layers.RandomFlip("horizontal_and_vertical"), layers.RandomRotation(0.08),
                              layers.RandomZoom(0.10), layers.RandomBrightness(0.10, value_range=(0, 1))],
                             name="augmentation")] if augment else []
    pool = layers.GlobalAveragePooling2D() if head == 'gap' else layers.Flatten()
    m = models.Sequential([
        layers.Input((*CNN_IMG_SIZE, 3)), *aug,
        layers.Conv2D(32, 3, padding='same', activation='relu'), layers.BatchNormalization(), layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding='same', activation='relu'), layers.BatchNormalization(), layers.MaxPooling2D(),
        layers.Conv2D(128, 3, padding='same', activation='relu'), layers.BatchNormalization(), layers.MaxPooling2D(),
        pool, layers.Dense(128, activation='relu'), layers.Dropout(0.5),
        layers.Dense(len(QUALITY_CLASSES), activation='softmax')])
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return m
m0 = build_cnn(); m0.summary()
n_params = int(m0.count_params()); n_train = int(sum(np.prod(w.shape) for w in m0.trainable_weights))
print(f"Parámetros: {n_params:,} (entrenables {n_train:,})")
print(f"La misma red con Flatten en lugar de pooling global: {build_cnn(head='flatten').count_params():,} parámetros")''')

nb.md(r"""## 3. Entrenamiento: variante de datos y semillas
Pérdida de validación para `EarlyStopping` (paciencia 6) y `ReduceLROnPlateau`.
La variante ganadora es la de **menor pérdida de validación**; el test no interviene.""")
nb.code(r'''def train(Xt, yt, seed, tag, Xv=None, augment=True, weighted=True):
    Xv = Xva if Xv is None else Xv
    tf.keras.utils.set_random_seed(seed)
    cw = dict(enumerate(compute_class_weight('balanced', classes=np.unique(yt), y=yt))) if weighted else None
    cbs = [callbacks.EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True),
           callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-5)]
    m = build_cnn(augment); t = time.time()
    h = m.fit(Xt, yt, validation_data=(Xv, yva), epochs=MAX_EPOCHS, batch_size=32,
              class_weight=cw, callbacks=cbs, verbose=2)
    secs = time.time() - t
    pv = m.predict(Xv, verbose=0)
    f1v = f1_score(yva, pv.argmax(1), average='macro')
    vloss = float(min(h.history['val_loss']))
    print(f"[{tag} | semilla {seed}] {secs:.0f} s | mejor época {int(np.argmin(h.history['val_loss']))+1}/{len(h.history['loss'])} "
          f"| val_loss={vloss:.4f} | F1 val={f1v:.4f}")
    return m, h.history, secs, f1v, vloss

runs = {'sin Mixed': [], 'con Mixed': []}
for vname, mask in [('sin Mixed', ~is_mix), ('con Mixed', np.ones(len(ytr), bool))]:
    for s in SEEDS:
        runs[vname].append(train(Xtr[mask], ytr[mask], s, vname))''')

nb.code(r'''summ = pd.DataFrame([{'variante': v, 'semilla': s, 'F1 val': r[3], 'val_loss': r[4], 'segundos': r[2]}
                     for v, rr in runs.items() for s, r in zip(SEEDS, rr)])
print(summ.round(4).to_string(index=False))
agg = summ.groupby('variante')[['F1 val', 'val_loss', 'segundos']].agg(['mean', 'std']).round(4)
print("\nPor variante (media y desviación entre semillas):"); print(agg.to_string())
means = summ.groupby('variante')['val_loss'].mean()
# Parsimonia: Mixed solo si baja la pérdida de validación en más de un 2 % relativo
best_tag = 'con Mixed' if means['con Mixed'] < 0.98 * means['sin Mixed'] else 'sin Mixed'
print(f"\nVariante elegida (por validación): {best_tag}")
summ.to_csv(MODELS_DIR / "ablation_cnn.csv", index=False)
TIMES['train_total_s'] = float(summ['segundos'].sum())
TIMES['train_chosen_s'] = float(summ[summ.variante == best_tag]['segundos'].mean())''')

nb.md(r"""### 3.1 Vista de entrada y ablaciones (una semilla, validación)
Con la variante de datos elegida: (a) solo la fruta en lugar de la foto completa; (b) sin
aumento de datos; (c) sin pesos de clase. La vista solo cambia si mejora la pérdida de
validación en más de un 2 %; las otras dos son diagnósticas.""")
nb.code(r'''mask = np.ones(len(ytr), bool) if best_tag == 'con Mixed' else ~is_mix
Xtr_f, _, _ = load_df(m_tr, 'fruit'); Xva_f, _, _ = load_df(m_va, 'fruit')
extra = {
    'solo la fruta': train(Xtr_f[mask], ytr[mask], SEEDS[0], 'solo la fruta', Xv=Xva_f),
    'sin aumento': train(Xtr[mask], ytr[mask], SEEDS[0], 'sin aumento', augment=False),
    'sin pesos de clase': train(Xtr[mask], ytr[mask], SEEDS[0], 'sin pesos', weighted=False),
}
ref = runs[best_tag][0]
abl = pd.DataFrame([{'configuración': 'referencia (semilla 1)', 'F1 val': ref[3], 'val_loss': ref[4]}] +
                   [{'configuración': k, 'F1 val': r[3], 'val_loss': r[4]} for k, r in extra.items()])
print(abl.round(4).to_string(index=False))
abl.to_csv(MODELS_DIR / "cnn_variants_val.csv", index=False)
TIMES['train_total_s'] += float(sum(r[2] for r in extra.values()))
VIEW = 'fruit' if extra['solo la fruta'][4] < 0.98 * ref[4] else 'full'
if VIEW == 'fruit':
    runs[best_tag] = [extra['solo la fruta']]
    Xtr, Xva = Xtr_f, Xva_f
    Xte, _, _ = load_df(m_te, 'fruit')
print("Vista elegida para la CNN:", VIEW)''')

nb.md(r"""### 3.2 Comparación con *transfer learning*
MobileNetV2 preentrenada en ImageNet, congelada, con la misma partición y los mismos
pesos de clase. Es una referencia de cuánto se deja de ganar al entrenar desde cero; no
es candidata a la aplicación. Requiere descargar los pesos (conexión a internet).""")
nb.code(r'''TL = None
try:
    tf.keras.utils.set_random_seed(SEED)
    base_net = tf.keras.applications.MobileNetV2(input_shape=(*CNN_IMG_SIZE, 3), include_top=False,
                                                 weights=None if SMOKE else 'imagenet', pooling='avg')
    base_net.trainable = False
    tl = models.Sequential([layers.Input((*CNN_IMG_SIZE, 3)), layers.Rescaling(2.0, offset=-1.0), base_net,
                            layers.Dropout(0.3), layers.Dense(len(QUALITY_CLASSES), activation='softmax')])
    tl.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    cw = dict(enumerate(compute_class_weight('balanced', classes=np.unique(ytr[mask]), y=ytr[mask])))
    t = time.time()
    tl.fit(Xtr[mask], ytr[mask], validation_data=(Xva, yva), epochs=MAX_EPOCHS, batch_size=32, class_weight=cw,
           callbacks=[callbacks.EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)], verbose=2)
    TL = {'f1_val': float(f1_score(yva, tl.predict(Xva, verbose=0).argmax(1), average='macro')),
          'params': int(tl.count_params()), 'segundos': time.time() - t}
    print("MobileNetV2 congelada:", TL)
except Exception as e:
    print("PENDIENTE: no se pudo ejecutar la comparación con transfer learning:", repr(e))
json.dump(TL, open(MODELS_DIR / "transfer_val.json", "w"))''')

nb.md(r"""### 3.3 Ajuste fino y red multitarea (validación)
(a) MobileNetV2 descongelando sus últimas 30 capas con tasa 1e-5 (la normalización por
lotes queda congelada). (b) La CNN propia con un tronco compartido y tres salidas:
calidad, fruta y tamaño.""")
nb.code(r'''VARIANTS = {}
if TL is not None:
    base_net.trainable = True
    for layer in base_net.layers[:-30]: layer.trainable = False
    for layer in base_net.layers[-30:]:
        if isinstance(layer, layers.BatchNormalization): layer.trainable = False
    tl.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    tl.fit(Xtr[mask], ytr[mask], validation_data=(Xva, yva), epochs=MAX_EPOCHS, batch_size=32, class_weight=cw,
           callbacks=[callbacks.EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True)], verbose=2)
    VARIANTS['MobileNetV2 con ajuste fino'] = float(f1_score(yva, tl.predict(Xva, verbose=0).argmax(1), average='macro'))

from src.config import SIZE_CLASSES
fruits = sorted(set(m_tr['fruit']))
def heads(m, y):
    fr = np.array([fruits.index(f) if f in fruits else 0 for f in m['fruit']])
    sz = np.array([SIZE_CLASSES.index(s) for s in m['size']])
    return {'calidad': y, 'fruta': fr, 'tamano': sz}
tf.keras.utils.set_random_seed(SEED)
full = build_cnn()
inp = layers.Input((*CNN_IMG_SIZE, 3)); h = inp
for layer in full.layers[:-1]:
    h = layer(h)
outs = {'calidad': layers.Dense(len(QUALITY_CLASSES), activation='softmax', name='calidad')(h),
        'fruta': layers.Dense(len(fruits), activation='softmax', name='fruta')(h),
        'tamano': layers.Dense(len(SIZE_CLASSES), activation='softmax', name='tamano')(h)}
multi = models.Model(inp, outs)
multi.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss={k: 'sparse_categorical_crossentropy' for k in outs},
              loss_weights={'calidad': 1.0, 'fruta': 0.3, 'tamano': 0.3})
multi.fit(Xtr[mask], heads(m_tr[mask], ytr[mask]), validation_data=(Xva, heads(m_va, yva)), epochs=MAX_EPOCHS,
          batch_size=32, callbacks=[callbacks.EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)], verbose=2)
pm = multi.predict(Xva, verbose=0)
VARIANTS['CNN multitarea (calidad)'] = float(f1_score(yva, pm['calidad'].argmax(1), average='macro'))
VARIANTS['CNN multitarea (fruta, exactitud)'] = float(np.mean(pm['fruta'].argmax(1) == heads(m_va, yva)['fruta']))
VARIANTS['CNN multitarea (tamaño, exactitud)'] = float(np.mean(pm['tamano'].argmax(1) == heads(m_va, yva)['tamano']))
for k, v in VARIANTS.items(): print(f"{k:36s}: {v:.4f}")
json.dump(VARIANTS, open(MODELS_DIR / "cnn_extra_val.json", "w"), indent=1, ensure_ascii=False)''')

nb.md("## 4. Curvas de aprendizaje y diagnóstico de sobreajuste (variante elegida)")
nb.code(r'''rr = runs[best_tag]; k = int(np.argmin([r[4] for r in rr]))      # semilla con menor val_loss
model, hist, secs, f1v, vloss = rr[k]
be = int(np.argmin(hist['val_loss']))
print(f"Mejor época {be+1}: acc train={hist['accuracy'][be]:.4f} val={hist['val_accuracy'][be]:.4f} | "
      f"loss train={hist['loss'][be]:.4f} val={hist['val_loss'][be]:.4f} | brecha de pérdida={hist['val_loss'][be]-hist['loss'][be]:.4f}")
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for a, key, t in [(ax[0], 'loss', 'Pérdida'), (ax[1], 'accuracy', 'Exactitud')]:
    a.plot(hist[key], label='entrenamiento'); a.plot(hist['val_' + key], label='validación')
    a.axvline(be, color='gray', ls=':', label=f'época elegida ({be+1})'); a.set_title(t); a.set_xlabel('época'); a.legend()
plt.tight_layout(); plt.savefig(FIGURES_DIR / "fase4_cnn_curvas.pdf", bbox_inches="tight"); plt.show()
json.dump({k: [float(x) for x in v] for k, v in hist.items()}, open(MODELS_DIR / "cnn_history.json", "w"))''')

nb.md(r"""## 5. Calibración y umbral (validación) y evaluación única en test""")
nb.code(r'''pv = model.predict(Xva, verbose=0); pt = model.predict(Xte, verbose=0)
T = cal.temperature_scale(np.log(np.clip(pv, 1e-9, 1)), yva)
def temp(p, T):
    z = np.log(np.clip(p, 1e-9, 1)) / T; z -= z.max(1, keepdims=True); q = np.exp(z); return q / q.sum(1, keepdims=True)
thr = cal.pick_threshold(yva, temp(pv, T), max_risk=0.05)
print(f"T={T:.2f} | ECE val {cal.ece(yva,pv):.4f} → {cal.ece(yva,temp(pv,T)):.4f} | umbral(riesgo≤5%)={thr:.2f}")
m_ex = load_manifest('external')
if len(m_ex):
    Xex, yex, m_ex = load_df(m_ex, VIEW)
    pex, ex_paths = model.predict(Xex, verbose=0), m_ex['path'].values.astype(str)
else:
    pex, ex_paths, yex = np.zeros((0, 3)), np.zeros(0).astype(str), np.zeros(0, int)
train_f1 = float(f1_score(ytr[mask], model.predict(Xtr[mask], verbose=0).argmax(1), average='macro'))
np.savez(MODELS_DIR / "preds_cnn.npz", external_path=ex_paths, y_external=yex, cnn_external=pex,
         cnn_train_f1=train_f1, test_path=m_te['path'].values.astype(str), y_test=yte,
         val_path=m_va['path'].values.astype(str), y_val=yva, cnn_val=pv, cnn_test=pt, cnn_T=T, cnn_threshold=thr)
json.dump({'temperature': float(T), 'threshold': float(thr), 'variant': best_tag, 'view': VIEW, 'selected_by': 'validación'},
          open(MODELS_DIR / "cnn_inference.json", "w"), indent=1, ensure_ascii=False)
print(f"CNN ({best_tag}) test: accuracy={np.mean(pt.argmax(1)==yte):.3f} | f1_macro={f1_score(yte,pt.argmax(1),average='macro'):.3f}")''')

nb.md("## 6. Tiempos, energía estimada y latencia")
nb.code(r'''imgs = [load_image_rgb(p) for p in m_te['abs_path'].head(40 if SMOKE else 100)]
batch1 = [(np.expand_dims(cv2.resize(i, CNN_IMG_SIZE).astype('float32') / 255.0, 0),) for i in imgs if i is not None]
lat = latency_ms(lambda x: model.predict(x, verbose=0), batch1)
e_lo, e_hi = energy_kwh(TIMES['train_total_s'])
print(f"Latencia (1 imagen ya redimensionada, solo predict): mediana {lat['median_ms']:.1f} ms | p95 {lat['p95_ms']:.1f} ms")
print(f"Entrenamiento total {TIMES['train_total_s']/60:.1f} min -> energía estimada {e_lo:.3f}–{e_hi:.3f} kWh (potencia SUPUESTA, no medida)")
TIMES.update({'latency_cnn': lat, 'params': n_params, 'params_trainable': n_train, 'best_variant': best_tag,
              'energy_kwh_est': [e_lo, e_hi], 'n_seeds': N_SEEDS, 'best_epoch': be + 1, 'epochs_run': len(hist['loss'])})
json.dump(TIMES, open(MODELS_DIR / "cnn_timing.json", "w"), indent=1)
model.save(MODELS_DIR / "cnn_quality.keras")
print("Modelo guardado en models/saved/cnn_quality.keras")''')

nb.md(r"""## Resumen
- Variante de datos elegida por **validación**; test evaluado una sola vez.
- Semillas, parámetros, tiempos y latencia reportados; energía **estimada** con potencia supuesta.
- Probabilidades de val/test guardadas (`preds_cnn.npz`) para la evaluación unificada.

**Siguiente:** Fase 5 — Evaluación.""")

nb.write(OUT, timeout=21600)
