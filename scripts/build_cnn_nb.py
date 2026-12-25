"""Genera notebooks/4_modeling/cnn.ipynb (FRUIT_EXECUTE=1 para ejecutarlo)."""
from _nbtools import BOOT, NB, ROOT

OUT = ROOT / "notebooks/4_modeling/cnn.ipynb"
nb = NB()

nb.md(r"""# Fase 4 (parte B): redes neuronales convolucionales
**Proyecto:** FruitVision, clasificación de calidad y tamaño de frutas

---
Se comparan tres redes con la misma partición, los mismos pesos y el mismo criterio:

| Red | Por qué se prueba |
|---|---|
| CNN simple | La que propone el enunciado: tres bloques Conv–BN–MaxPool. Punto de partida |
| CNN residual con atención por canal | Entrenada desde cero, más profunda. ¿Basta con mejor arquitectura? |
| MobileNetV2 con ajuste fino | Con pocas frutas distintas, partir de filtros aprendidos en ImageNet suele necesitar menos datos |

**Hipótesis.** Una CNN ve la forma y la posición de los defectos, que un histograma de
color pierde, así que debería superar a los modelos clásicos. No se da por hecho: la
decide el conjunto de validación, y la Fase 5 prueba si la diferencia es significativa.

**Por qué las CNN perdieron en varios proyectos del curso, y qué se cambia aquí**

| Causa observada | Medida |
|---|---|
| Entrada de 64 a 128 px con fondo: el defecto ocupa pocos píxeles | Fruta aislada y recortada, 128 y 160 px |
| Entrenamiento desde cero con pocas frutas distintas | Ajuste fino como candidata, no solo como referencia |
| Ráfagas que cuentan muchas veces la misma fruta | Peso $1/\lvert g\rvert$ por grupo de tomas |
| Pesos de clase extremos que colapsan la red | Suma de pesos igual por clase, con recorte de gradiente |
| Parada temprana con paciencia corta y F1 ruidoso | Paciencia 10 sobre la pérdida y tasa con decaimiento coseno |
| Salida nominal para una escala ordinal | Modelo de umbrales acumulados |
| Nitidez, compresión o mano como pista | Aumento que los hace aparecer en todas las clases |

**Reglas.** La red se elige por validación. El test se evalúa una vez, con la red ya elegida.""")

nb.code(BOOT + r'''
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import json, time
import numpy as np, pandas as pd, cv2
import matplotlib.pyplot as plt, seaborn as sns
sns.set_theme(style="whitegrid")
import tensorflow as tf
from sklearn.metrics import f1_score, cohen_kappa_score
from src.config import QUALITY_CLASSES, SIZE_CLASSES, CNN_IMG_SIZE, TRANSFER_IMG_SIZE, MODELS_DIR, FIGURES_DIR, SEED
from src.data.preprocessing import load_manifest
from src.data.paths import load_image_rgb
from src.data.views import apply_view
from src.models import calibration as cal, cnn as C
from src.models.metrics import ordinal_mae
from src.models.profiling import latency_ms, energy_kwh

N_SEEDS = 1 if SMOKE else int(os.environ.get('FRUIT_SEEDS', '3'))   # media ± desviación entre semillas
EPOCHS = 2 if SMOKE else int(os.environ.get('FRUIT_EPOCHS', '60'))
SEEDS = [SEED + 1000 * k for k in range(N_SEEDS)]
SIZE, SIZE_T = CNN_IMG_SIZE[0], TRANSFER_IMG_SIZE
TIMES = {}
print("TF", tf.__version__, "| GPU:", [d.name for d in tf.config.list_physical_devices('GPU')] or "no", "| semillas", SEEDS)''')

nb.md(r"""## 1. Imágenes y pesos
Las imágenes se guardan como enteros de 8 bits en [0, 255]; cada red incluye su
normalización, $x' = x/127{,}5 - 1$, para que entrenamiento y aplicación no puedan diferir.
Los pesos siguen

$$w_i \propto \frac{1}{\lvert g(i)\rvert},\qquad \sum_{i:\,y_i=k} w_i = \frac{N}{K},$$

es decir, cada fruta distinta cuenta igual dentro de su clase y las tres clases pesan lo mismo.""")
nb.code(r'''def load_df(m, view='full', size=SIZE):
    X = np.zeros((len(m), size, size, 3), np.uint8); keep = np.ones(len(m), bool)
    for i, p in enumerate(m['abs_path']):
        im = load_image_rgb(p)
        if im is None: keep[i] = False; continue
        X[i] = cv2.resize(apply_view(im, view), (size, size), interpolation=cv2.INTER_AREA)
    m = m[keep].reset_index(drop=True)
    return X[keep], m['quality_idx'].values, m

m_tr, m_va, m_te = (load_manifest(s) for s in ('train', 'val', 'test'))
Xtr, ytr, m_tr = load_df(m_tr); Xva, yva, m_va = load_df(m_va); Xte, yte, m_te = load_df(m_te)
is_mix = (m_tr['source'] == 'mixed_seg').values
wva = C.sample_weights(yva, m_va['group_id'])
print(f"train={len(Xtr)} imágenes, {m_tr['group_id'].nunique()} grupos (mixed_seg={is_mix.sum()}) | val={len(Xva)} | test={len(Xte)}")
print(m_tr.groupby('quality').agg(imagenes=('path', 'size'), frutas_distintas=('group_id', 'nunique')).to_string())''')

nb.md(r"""### 1.1 Qué ve la red
El aumento gira, voltea y escala la fruta, baja la resolución, cambia el brillo y abre
muescas en el borde como las que deja un dedo. No cambia el tono, que es señal de calidad.""")
nb.code(r'''aug = C.augmentation()
tf.keras.utils.set_random_seed(SEED)
pick = np.concatenate([np.where(ytr == k)[0][:2] for k in range(3)])
fig, ax = plt.subplots(len(pick), 6, figsize=(9, 1.6 * len(pick)), squeeze=False)
for i, j in enumerate(pick):
    ax[i, 0].imshow(Xtr[j]); ax[i, 0].set_ylabel(QUALITY_CLASSES[ytr[j]])
    for k in range(1, 6):
        ax[i, k].imshow(np.clip(aug(Xtr[j:j+1].astype('float32'), training=True)[0].numpy(), 0, 255).astype('uint8'))
for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
ax[0, 0].set_title('original'); plt.tight_layout()
plt.savefig(FIGURES_DIR / "fase4_aumento.pdf", bbox_inches="tight"); plt.show()''')

nb.md(r"""## 2. Arquitecturas y salida ordinal
Las tres terminan en un solo puntaje de deterioro $f(x)$ y dos umbrales:

$$P(y\le k\mid x)=\sigma\big(\theta_{k+1}-f(x)\big),\quad k=0,1,\qquad \theta_2-\theta_1 = 2\ln 2 + \mathrm{softplus}(\delta).$$

La separación mínima $2\ln 2$ garantiza que la distribución sea unimodal: si Premium es la
clase más probable, Estándar es la segunda. Se minimiza la entropía cruzada ponderada
$L=-\frac{1}{\sum_i w_i}\sum_i w_i\log P(y_i\mid x_i)$ con AdamW.""")
nb.code(r'''PARAMS = {}
for name, net in [('CNN simple', C.baseline(SIZE)), ('CNN residual', C.residual(SIZE)),
                  ('MobileNetV2 ajustada', C.transfer(SIZE_T, None))]:
    PARAMS[name] = int(net.count_params()); print(f"{name:22s} {PARAMS[name]:>10,} parámetros")
C.residual(SIZE).summary()''')

nb.md(r"""## 3. Entrenamiento de las tres candidatas
La MobileNetV2 se entrena en dos fases: primero solo la cabeza, después las capas altas de
la base con una tasa diez veces menor; las primeras capas y la normalización por lotes
quedan congeladas.""")
nb.code(r'''def scores(p, y):
    q = p.argmax(1)
    return {'F1 val': f1_score(y, q, average='macro'), 'kappa cuadrático': cohen_kappa_score(y, q, weights='quadratic'),
            'MAE ordinal': ordinal_mae(y, q)}

def weighted_nll(p, y, w):
    return float(np.average(-np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1)), weights=w))

def train(kind, seed, Xt, yt, g, Xv, augment=True, weighted=True):
    tf.keras.utils.set_random_seed(seed)
    w = C.sample_weights(yt, g) if weighted else np.ones(len(yt), 'float32')
    t = time.time()
    if kind == 'MobileNetV2 ajustada':
        net = C.transfer(SIZE_T, None if SMOKE else 'imagenet', augment)
        C.fit(net, Xt, yt, w, Xv, yva, wva, max(1, EPOCHS // 8), 2e-3, 4)
        C.unfreeze(net)
        h = C.fit(net, Xt, yt, w, Xv, yva, wva, max(1, EPOCHS // 2), 2e-4, 8)
    else:
        net = {'CNN simple': C.baseline, 'CNN residual': C.residual}[kind](SIZE, augment)
        h = C.fit(net, Xt, yt, w, Xv, yva, wva, EPOCHS, 2e-3, 10)
    p = C.predict_tta(net, Xv)
    row = {'red': kind, 'semilla': seed, **scores(p, yva), 'pérdida val': weighted_nll(p, yva, wva), 'minutos': (time.time() - t) / 60}
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    return net, h, p, row

base = ~is_mix; g_tr = m_tr['group_id'].values
try:
    Xtr_t, _, _ = load_df(m_tr, size=SIZE_T); Xva_t, _, _ = load_df(m_va, size=SIZE_T)
    KINDS = ['CNN simple', 'CNN residual', 'MobileNetV2 ajustada']
    if not SMOKE: C.transfer(SIZE_T, 'imagenet')
except Exception as e:
    print("ADVERTENCIA: no se pudieron cargar los pesos de ImageNet; MobileNetV2 queda fuera:", repr(e))
    KINDS = ['CNN simple', 'CNN residual']
DATA = {k: (Xtr_t, Xva_t) if k == 'MobileNetV2 ajustada' else (Xtr, Xva) for k in KINDS}
runs = {k: [train(k, s, DATA[k][0][base], ytr[base], g_tr[base], DATA[k][1]) for s in SEEDS] for k in KINDS}''')

nb.md(r"""### 3.1 Elección por validación
Se elige la red con mejor F1 macro medio entre semillas. Si otra con menos parámetros queda
a menos de una desviación estándar entre semillas, se prefiere la más liviana: con esa
diferencia no hay evidencia de que la grande sea mejor.""")
nb.code(r'''summ = pd.DataFrame([r[3] for rr in runs.values() for r in rr])
agg = summ.groupby('red')[['F1 val', 'kappa cuadrático', 'MAE ordinal', 'pérdida val', 'minutos']].agg(['mean', 'std'])
print(agg.round(4).to_string())
summ.to_csv(MODELS_DIR / "cnn_candidates_val.csv", index=False)
mean = summ.groupby('red')['F1 val'].mean(); top = mean.idxmax()
sd = summ.groupby('red')['F1 val'].std().fillna(0).get(top, 0.0)
CHOSEN = min((k for k in KINDS if mean[k] >= mean[top] - sd), key=PARAMS.get)
Xt_c, Xv_c = DATA[CHOSEN]; SIZE_C = Xt_c.shape[1]
print("\nRed elegida por validación:", CHOSEN)''')

nb.md(r"""### 3.2 Qué aporta cada decisión (ablación en validación, una semilla)
Con la red elegida se quita una decisión a la vez. La última fila añade los recortes de la
carpeta Mixed cuando existen. Ninguna fila cambia la red elegida.""")
nb.code(r'''abl = [{'configuración': 'completa', **runs[CHOSEN][0][3]}]
for tag, kw in [('sin aumento', dict(augment=False)), ('sin pesos', dict(weighted=False))]:
    abl.append({'configuración': tag, **train(CHOSEN, SEEDS[0], Xt_c[base], ytr[base], g_tr[base], Xv_c, **kw)[3]})
if is_mix.any():
    abl.append({'configuración': 'con recortes de Mixed', **train(CHOSEN, SEEDS[0], Xt_c, ytr, g_tr, Xv_c)[3]})
abl = pd.DataFrame(abl).drop(columns=['red', 'semilla']); print(abl.round(4).to_string(index=False))
abl.to_csv(MODELS_DIR / "ablation_cnn.csv", index=False)''')

nb.md(r"""### 3.3 Nominal frente a ordinal
Misma red con softmax de tres salidas independientes. Se compara el F1, los errores de dos
niveles y cuántas predicciones ponen a Descarte como segunda opción de una Premium, o al revés.""")
nb.code(r'''from src.models.ordinal import is_unimodal
def nominal(net):
    feats = net.get_layer('calidad_deterioro').input
    return tf.keras.Model(net.input, tf.keras.layers.Dense(3, activation='softmax')(feats))
tf.keras.utils.set_random_seed(SEEDS[0])
soft = nominal(C.residual(SIZE) if CHOSEN == 'MobileNetV2 ajustada' else {'CNN simple': C.baseline, 'CNN residual': C.residual}[CHOSEN](SIZE))
C.fit(soft, Xtr[base], ytr[base], C.sample_weights(ytr[base], g_tr[base]), Xva, yva, wva, EPOCHS, 2e-3, 10)
ref_kind = 'CNN residual' if CHOSEN == 'MobileNetV2 ajustada' else CHOSEN
rows = []
for name, p in [('softmax nominal', C.predict_tta(soft, Xva)), ('umbrales acumulados', runs[ref_kind][0][2])]:
    rows.append({'salida': name, 'red': ref_kind, **scores(p, yva), 'errores de dos niveles': int(np.sum(np.abs(p.argmax(1) - yva) == 2)),
                 'incoherentes %': 100 * float(np.mean(~is_unimodal(p)))})
nom = pd.DataFrame(rows); print(nom.round(4).to_string(index=False)); nom.to_csv(MODELS_DIR / "cnn_ordinal_val.csv", index=False)''')

nb.md("## 4. Curvas de aprendizaje y diagnóstico de sobreajuste")
nb.code(r'''k = int(np.argmin([r[3]['pérdida val'] for r in runs[CHOSEN]]))     # semilla con menor pérdida de validación
model, hist, pv, row = runs[CHOSEN][k]
be = int(np.argmin(hist['val_loss']))
print(f"Mejor época {be+1}/{len(hist['loss'])}: pérdida train={hist['loss'][be]:.4f} val={hist['val_loss'][be]:.4f} | "
      f"exactitud train={hist['accuracy'][be]:.4f} val={hist['val_accuracy'][be]:.4f}")
print("La pérdida de entrenamiento se mide con aumento y dropout activos, por eso puede superar a la de validación.")
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for a, key, t in [(ax[0], 'loss', 'Pérdida'), (ax[1], 'accuracy', 'Exactitud')]:
    a.plot(hist[key], label='entrenamiento'); a.plot(hist['val_' + key], label='validación')
    a.axvline(be, color='gray', ls=':', label=f'época elegida ({be+1})'); a.set_title(t); a.set_xlabel('época'); a.legend()
plt.tight_layout(); plt.savefig(FIGURES_DIR / "fase4_cnn_curvas.pdf", bbox_inches="tight"); plt.show()
json.dump({k_: [float(x) for x in v] for k_, v in hist.items()}, open(MODELS_DIR / "cnn_history.json", "w"))''')

nb.md("## 5. Calibración en validación y evaluación única en test")
nb.code(r'''Xte_c = Xte if SIZE_C == SIZE else load_df(m_te, size=SIZE_C)[0]
pt = C.predict_tta(model, Xte_c)
T = cal.temperature_scale(np.log(np.clip(pv, 1e-9, 1)), yva)
thr = cal.pick_threshold(yva, cal.calibrated(pv, T), max_risk=0.05)
print(f"T={T:.2f} | ECE val {cal.ece(yva,pv):.4f} → {cal.ece(yva,cal.calibrated(pv,T)):.4f} | umbral(riesgo≤5%)={thr:.2f}")
m_ex = load_manifest('external')
if len(m_ex):
    Xex, yex, m_ex = load_df(m_ex, size=SIZE_C)
    pex, ex_paths = C.predict_tta(model, Xex), m_ex['path'].values.astype(str)
else:
    pex, ex_paths, yex = np.zeros((0, 3)), np.zeros(0).astype(str), np.zeros(0, int)
train_f1 = float(f1_score(ytr[base], C.predict_tta(model, Xt_c[base]).argmax(1), average='macro'))
np.savez(MODELS_DIR / "preds_cnn.npz", external_path=ex_paths, y_external=yex, cnn_external=pex,
         cnn_train_f1=train_f1, test_path=m_te['path'].values.astype(str), y_test=yte,
         val_path=m_va['path'].values.astype(str), y_val=yva, cnn_val=pv, cnn_test=pt, cnn_T=T, cnn_threshold=thr)
json.dump({'temperature': float(T), 'threshold': float(thr), 'variant': CHOSEN, 'view': 'full', 'img_size': SIZE_C,
           'selected_by': 'validación'}, open(MODELS_DIR / "cnn_inference.json", "w"), indent=1, ensure_ascii=False)
print(f"{CHOSEN} | F1 train={train_f1:.3f} val={row['F1 val']:.3f} test={f1_score(yte, pt.argmax(1), average='macro'):.3f}")''')

nb.md("## 6. Tiempos, energía estimada y latencia")
nb.code(r'''from src.app.inference import cnn_probabilities
imgs = [im for im in (load_image_rgb(p) for p in m_te['abs_path'].head(40 if SMOKE else 100)) if im is not None]
lat = latency_ms(lambda im: cnn_probabilities(model, im), [(im,) for im in imgs])
total = 60 * float(summ['minutos'].sum() + abl['minutos'].iloc[1:].sum())
e_lo, e_hi = energy_kwh(total)
print(f"Latencia por fruta, con cuatro vistas: mediana {lat['median_ms']:.1f} ms | p95 {lat['p95_ms']:.1f} ms")
print(f"Entrenamiento total {total/60:.1f} min, energía estimada {e_lo:.3f}–{e_hi:.3f} kWh (potencia SUPUESTA, no medida)")
TIMES = {'train_total_s': total, 'latency_cnn': lat, 'params': PARAMS[CHOSEN], 'params_all': PARAMS, 'best_variant': CHOSEN,
         'energy_kwh_est': [e_lo, e_hi], 'n_seeds': N_SEEDS, 'best_epoch': be + 1, 'epochs_run': len(hist['loss'])}
json.dump(TIMES, open(MODELS_DIR / "cnn_timing.json", "w"), indent=1, ensure_ascii=False)
model.save(MODELS_DIR / "cnn_quality.keras")
print("Modelo guardado en models/saved/cnn_quality.keras")''')

nb.md(r"""## Resumen
Complete esta celda con los datos reales: qué red se eligió y por cuánto; qué decisión de
la ablación aportó más; si la salida ordinal redujo los errores de dos niveles; y la brecha
entre entrenamiento, validación y test.

**Siguiente:** Fase 5, que compara la red con los modelos clásicos sobre el mismo test y
dice si la diferencia es significativa.""")

nb.write(OUT, timeout=86400)
