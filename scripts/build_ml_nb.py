"""Genera notebooks/4_modeling/ml_models.ipynb (FRUIT_EXECUTE=1 para ejecutarlo)."""
from _nbtools import BOOT, NB, ROOT

OUT = ROOT / "notebooks/4_modeling/ml_models.ipynb"
nb = NB()

nb.md(r"""# Fase 4 (parte A) — Modelos de aprendizaje automático clásico
**Proyecto:** FruitVision — Clasificación de calidad y tamaño de frutas

---
Dos modelos finalistas sobre descriptores HOG + histogramas HSV (1860 dimensiones):
**Random Forest** (bagging) y **XGBoost** (boosting). Se eligieron por ser dos
familias de árboles con sesgos distintos, sin necesidad de GPU ni de escalar
variables. Como evidencia de que no se descartaron alternativas sin mirarlas,
también se evalúan **SVM con núcleo RBF** y **regresión logística** (secciones 3.2).

**Regla de selección (corrige la versión original):** hiperparámetros y variantes de
datos se eligen con **validación cruzada agrupada** (por casi-duplicados) en train y con
el **F1-macro de validación**. El **test se evalúa una sola vez**, al final, con el
modelo ya elegido.""")

nb.code(BOOT + r'''
import time, json, joblib
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
sns.set_theme(style="whitegrid")
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_val_score
import cv2
import xgboost as xgb

from src.config import (QUALITY_CLASSES, MODELS_DIR, FIGURES_DIR, SEED, CV_FOLDS,
                        LOW_CONFIDENCE_THRESHOLD)
from src.data.preprocessing import load_manifest, load_size_thresholds
from src.data.paths import load_image_rgb
from src.features.extract import build_feature_matrix, extract_features
from src.features.handcrafted import family_slices
from src.data.views import CONTROL_VIEWS
from src.models.selection import Candidate, fit_candidates, pick_best
from src.models import calibration as cal
from src.models.profiling import latency_ms
TIMES = {}
N_HOG = 1764''')

nb.md(r"""## 1. ¿Qué representación y qué preprocesamiento? (decidido con validación)
Se comparan, con el mismo XGBoost de parámetros fijos y sin recortes de Mixed:
- **descriptores:** HOG + HSV (1860), interpretables dentro de la máscara (color, manchas,
  textura, forma) o ambos;
- **vista:** foto completa, solo la fruta (fondo gris, relleno a cuadrado sin deformar) o
  foto con iluminación normalizada (CLAHE).

El test no se usa. La foto completa es la opción por defecto: otra combinación debe
superarla en más de 1 punto de F1 de validación.""")
nb.code(r'''m_tr, m_va, m_te = load_manifest('train'), load_manifest('val'), load_manifest('test')
m_ex = load_manifest('external')

def matrix(m, name, kind, view):
    X, y, keep = build_feature_matrix(m, name, return_keep=True, kind=kind, view=view)
    return m[keep].reset_index(drop=True), X, y

def quick_model():
    return xgb.XGBClassifier(n_estimators=60 if SMOKE else 200, max_depth=4, learning_rate=0.1,
                             tree_method='hist', random_state=SEED, n_jobs=-1)

def score_representation(kind, view):
    mt, Xt, yt = matrix(m_tr, 'train', kind, view)
    mv, Xv, yv = matrix(m_va, 'val', kind, view)
    keep = (mt['source'] != 'mixed_seg').values
    est = quick_model().fit(Xt[keep], yt[keep], sample_weight=compute_sample_weight('balanced', yt[keep]))
    return f1_score(yv, est.predict(Xv), average='macro')

rep = []
for kind in ['hog_hsv', 'handcrafted', 'combined']:
    for view in ['full', 'fruit', 'clahe']:
        t = time.time(); f1v = score_representation(kind, view)
        rep.append({'descriptores': kind, 'vista': view, 'F1 val': f1v, 'segundos': time.time() - t})
rep = pd.DataFrame(rep).sort_values('F1 val', ascending=False)
print(rep.round(4).to_string(index=False))
rep.to_csv(MODELS_DIR / "representation_val.csv", index=False)
default = float(rep[(rep.descriptores == 'hog_hsv') & (rep.vista == 'full')]['F1 val'].iloc[0])
top = rep.iloc[0]
KIND, VIEW = (top.descriptores, top.vista) if top['F1 val'] - default > 0.01 else ('hog_hsv', 'full')
print(f"\\nElegido: descriptores={KIND}, vista={VIEW}")''')

nb.md(r"""### 1.1 Controles de atajo: ¿cuánto se predice sin ver lo que se evalúa?
Se entrena el mismo modelo viendo solo el borde, solo el fondo o solo la silueta, y
también un árbol que solo conoce las condiciones de captura (brillo, nitidez, color del
borde, dimensiones y peso del archivo). Ninguno es candidato. **Si alguno se acerca al
modelo real, parte de su acierto no viene de la calidad de la fruta.**""")
nb.code(r'''from src.data.audit import image_issue

def capture_conditions(m):
    rows = []
    for p in m['abs_path']:
        im = load_image_rgb(p)
        g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        ring = np.concatenate([im[0], im[-1], im[:, 0], im[:, -1]]).mean(0)
        rows.append([g.mean(), g.std(), cv2.Laplacian(g, cv2.CV_64F).var(), *ring,
                     im.shape[0], im.shape[1], pathlib.Path(p).stat().st_size])
    return np.array(rows)

ctrl = [{'entrada': view, 'F1 val': score_representation('hog_hsv', view)} for view in CONTROL_VIEWS]
tr_clean = m_tr[m_tr['source'] != 'mixed_seg']
tree = RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=SEED, n_jobs=-1)
tree.fit(capture_conditions(tr_clean), tr_clean['quality_idx'])
ctrl.append({'entrada': 'condiciones de captura', 'F1 val': f1_score(m_va['quality_idx'], tree.predict(capture_conditions(m_va)), average='macro')})
ctrl.append({'entrada': f'modelo real ({KIND}, {VIEW})', 'F1 val': score_representation(KIND, VIEW)})
ctrl = pd.DataFrame(ctrl); print(ctrl.round(4).to_string(index=False))
ctrl.to_csv(MODELS_DIR / "shortcut_controls.csv", index=False)''')

nb.md("## 1.2 Matrices de la representación elegida")
nb.code(r'''m_tr, Xtr, ytr = matrix(m_tr, 'train', KIND, VIEW)
m_va, Xva, yva = matrix(m_va, 'val', KIND, VIEW)
m_te, Xte, yte = matrix(m_te, 'test', KIND, VIEW)
if len(m_ex):
    m_ex, Xex, yex = matrix(m_ex, 'external', KIND, VIEW)
else:
    Xex, yex = np.zeros((0, Xtr.shape[1]), np.float32), np.zeros(0, int)
is_mix = (m_tr['source'] == 'mixed_seg').values
FAM = {}
if KIND in ('hog_hsv', 'combined'):
    FAM.update({'HOG (forma)': np.arange(N_HOG), 'Color HSV': np.arange(N_HOG, N_HOG + 96)})
if KIND in ('handcrafted', 'combined'):
    off = N_HOG + 96 if KIND == 'combined' else 0
    FAM.update({f'interpretable: {k}': off + v for k, v in family_slices().items()})
print(f"train={len(m_tr)} (de ellos mixed_seg={is_mix.sum()}) | val={len(m_va)} | test={len(m_te)} | "
      f"externa={len(m_ex)} | dims={Xtr.shape[1]}")''')

nb.md(r"""## 2. Líneas base
Clase mayoritaria y azar estratificado. Se calculan en **validación** (el test no se
toca hasta la sección 8).""")
nb.code(r'''for strat in ['most_frequent', 'stratified']:
    d = DummyClassifier(strategy=strat, random_state=SEED).fit(Xtr, ytr)
    p = d.predict(Xva)
    print(f"{strat:14s} val: accuracy={np.mean(p==yva):.3f} | f1_macro={f1_score(yva,p,average='macro'):.3f}")''')

nb.md(r"""## 3. Búsqueda de hiperparámetros
Validación cruzada de 5 pliegues **estratificada y agrupada** (`StratifiedGroupKFold`,
grupos = casi-duplicados): una CV aleatoria dejaría ráfagas de la misma fruta a ambos
lados y sobrestimaría la puntuación con la que se elige. Se ajusta sobre el train
**sin** recortes de Mixed (etiquetas limpias); el efecto de Mixed se evalúa aparte (§4).""")
nb.code(r'''base = ~is_mix
Xb, yb, gb = Xtr[base], ytr[base], m_tr.loc[base, 'cv_group'].values
wb = compute_sample_weight('balanced', yb)

if SMOKE:
    RF_GRID  = {'n_estimators': [100], 'max_depth': [None], 'min_samples_split': [2]}
    XGB_GRID = {'learning_rate': [0.2], 'max_depth': [4], 'n_estimators': [100]}
    SVM_GRID = {'svc__C': [1.0]}; LR_GRID = {'logisticregression__C': [1.0]}
    KNN_GRID = {'kneighborsclassifier__n_neighbors': [3]}; MLP_GRID = {'mlpclassifier__alpha': [1e-3]}
else:
    RF_GRID  = {'n_estimators': [200, 400], 'max_depth': [None, 20], 'min_samples_split': [2, 5]}
    XGB_GRID = {'learning_rate': [0.05, 0.1, 0.3], 'max_depth': [4, 6, 8], 'n_estimators': [200, 400]}
    SVM_GRID = {'svc__C': [1, 10, 100], 'svc__gamma': ['scale', 1e-3, 1e-4]}
    KNN_GRID = {'kneighborsclassifier__n_neighbors': [1, 3, 5, 9, 15]}
    MLP_GRID = {'mlpclassifier__alpha': [1e-4, 1e-2], 'mlpclassifier__hidden_layer_sizes': [(64,), (128, 64)]}
    LR_GRID  = {'logisticregression__C': [0.01, 0.1, 1.0]}

print("Rangos de búsqueda:")
for n, g in [('Random Forest', RF_GRID), ('XGBoost', XGB_GRID), ('SVM RBF', SVM_GRID), ('Reg. logística', LR_GRID),
             ('KNN', KNN_GRID), ('MLP', MLP_GRID)]:
    print(f"  {n:15s} {g}")''')

nb.code(r'''cands = [
    Candidate('Random Forest', RandomForestClassifier(class_weight='balanced', random_state=SEED, n_jobs=-1),
              RF_GRID, Xb, yb, groups=gb),
    Candidate('XGBoost', xgb.XGBClassifier(tree_method='hist', random_state=SEED, n_jobs=-1, eval_metric='mlogloss'),
              XGB_GRID, Xb, yb, groups=gb, sample_weight=wb),
]
for c in cands:
    t = time.time(); fit_candidates([c], Xva, yva, cv=CV_FOLDS); TIMES[f'tuning_{c.name}_s'] = time.time() - t
    print(f"[{c.name}] {TIMES[f'tuning_{c.name}_s']:.0f} s | mejores: {c.best_params} | F1 CV agrupada={c.cv_f1:.4f} | F1 val={c.val_f1:.4f}")
rf_c, xg_c = cands''')

nb.md(r"""### 3.2 Alternativas evaluadas (justificación de la elección)
SVM RBF, regresión logística, KNN y un perceptrón multicapa, con estandarización dentro de un `Pipeline` (sin fuga).
Si no superan a los finalistas en validación, la elección queda respaldada por datos.""")
nb.code(r'''alts = [
    Candidate('SVM RBF', make_pipeline(StandardScaler(), SVC(kernel='rbf', class_weight='balanced')), SVM_GRID, Xb, yb, groups=gb),
    Candidate('Reg. logística', make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced')), LR_GRID, Xb, yb, groups=gb),
    Candidate('KNN', make_pipeline(StandardScaler(), KNeighborsClassifier()), KNN_GRID, Xb, yb, groups=gb),
    Candidate('MLP', make_pipeline(StandardScaler(), MLPClassifier(max_iter=400, random_state=SEED)), MLP_GRID, Xb, yb, groups=gb),
]
for c in alts:
    t = time.time(); fit_candidates([c], Xva, yva, cv=CV_FOLDS); TIMES[f'tuning_{c.name}_s'] = time.time() - t
alt_table = pd.DataFrame([{'modelo': c.name, 'F1 CV agrupada': c.cv_f1, 'F1 val': c.val_f1,
                           'mejores hiperparámetros': c.best_params, 'tiempo (s)': TIMES[f'tuning_{c.name}_s']}
                          for c in cands + alts]).set_index('modelo')
print(alt_table.round(4).to_string())
alt_table.to_csv(MODELS_DIR / "ml_candidates_val.csv")''')

nb.md(r"""### 3.3 Cuánto inflaría una validación cruzada sin agrupar
Mismo modelo y mismos datos, cambiando solo cómo se forman los pliegues. La diferencia
es lo que se habría ganado por reconocer ejemplares repetidos.""")
nb.code(r'''leak = {}
for name, cv, groups in [('por imagen', StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED), None),
                         ('por grupo', StratifiedGroupKFold(CV_FOLDS, shuffle=True, random_state=SEED), gb)]:
    leak[name] = float(cross_val_score(quick_model(), Xb, yb, cv=cv, groups=groups, scoring='f1_macro').mean())
    print(f"CV {name:10s}: F1-macro = {leak[name]:.4f}")
print(f"Inflación por no agrupar: {leak['por imagen'] - leak['por grupo']:+.4f}")
json.dump(leak, open(MODELS_DIR / "leakage_cv.json", "w"))''')

nb.md(r"""## 4. ¿Ayudan los recortes de Mixed? (decidido con validación)
Mismos hiperparámetros, dos conjuntos de entrenamiento: sin y con los recortes. Se
adopta **Mixed solo si mejora el F1 de validación en más de 1 punto** (parsimonia:
sus etiquetas vienen de una heurística no validada).""")
nb.code(r'''def fit_variant(c, X, y, w=None):
    est = clone(c.estimator).set_params(**c.best_params)
    t = time.time()
    est.fit(X, y, **({} if w is None else {'sample_weight': w}))
    return est, time.time() - t

rows, fitted = [], {}
for c in (rf_c, xg_c):
    use_w = c.sample_weight is not None
    for vname, mask in [('sin Mixed', base), ('con Mixed', np.ones(len(ytr), bool))]:
        Xt, yt = Xtr[mask], ytr[mask]
        w = compute_sample_weight('balanced', yt) if use_w else None
        est, secs = fit_variant(c, Xt, yt, w)
        f1v = f1_score(yva, est.predict(Xva), average='macro')
        fitted[(c.name, vname)] = est
        rows.append({'modelo': c.name, 'variante': vname, 'n_train': int(mask.sum()), 'F1 val': f1v, 'fit_s': secs})
var_tab = pd.DataFrame(rows)
print(var_tab.round(4).to_string(index=False))

chosen_variant = {}
for name in ['Random Forest', 'XGBoost']:
    s = var_tab[var_tab.modelo == name].set_index('variante')['F1 val']
    chosen_variant[name] = 'con Mixed' if s['con Mixed'] - s['sin Mixed'] > 0.01 else 'sin Mixed'
    print(f"{name}: variante elegida = {chosen_variant[name]} (Δ con–sin = {s['con Mixed']-s['sin Mixed']:+.4f})")
var_tab.to_csv(MODELS_DIR / "ablation_ml.csv", index=False)
rf = fitted[('Random Forest', chosen_variant['Random Forest'])]
xg = fitted[('XGBoost', chosen_variant['XGBoost'])]
TIMES['fit_RF_s'] = float(var_tab[(var_tab.modelo=='Random Forest') & (var_tab.variante==chosen_variant['Random Forest'])].fit_s.iloc[0])
TIMES['fit_XGB_s'] = float(var_tab[(var_tab.modelo=='XGBoost') & (var_tab.variante==chosen_variant['XGBoost'])].fit_s.iloc[0])''')

nb.md(r"""### 4.1 Variante con pesos que equilibran la fuente
Si la fuente (Kaggle/propia) está asociada a la clase, el modelo puede aprender la
fuente. Esta variante pondera cada celda (clase × fuente) para que todas pesen igual
en el ajuste, lo que rompe esa asociación en el espacio ponderado. **No se elige por
validación** (que comparte la misma confusión): se entrena para compararla en la
Fase 5 con el experimento leave-one-source-out.""")
nb.code(r'''cell = (m_tr.loc[base, 'quality'].astype(str) + '|' + m_tr.loc[base, 'source'].astype(str)).values
cnt = pd.Series(cell).value_counts()
w_src = np.array([1.0 / cnt[c] for c in cell]); w_src = w_src / w_src.mean()
xg_src = clone(xg_c.estimator).set_params(**xg_c.best_params).fit(Xtr[base], ytr[base], sample_weight=w_src)
print("Celdas clase×fuente en train (sin Mixed):"); print(cnt.sort_index().to_string())
print(f"F1 val (pesos por fuente) = {f1_score(yva, xg_src.predict(Xva), average='macro'):.4f}")''')

nb.md(r"""## 5. Calibración y umbral de abstención (ajustados en validación)
Las probabilidades de un bosque o de boosting no están necesariamente calibradas. Se
ajusta una **temperatura** *T* (softmax(log p / T)) minimizando la entropía cruzada en
validación y se elige el umbral de confianza más bajo cuyo **riesgo selectivo** en
validación es ≤ 5 %. Ambos se guardan y los usa la aplicación.

La calidad es **ordinal**. Un clasificador nominal puede decir «Premium 60 %, Descarte
30 %, Estándar 10 %», que no tiene sentido. Tras calibrar se aplica la proyección unimodal
de `src/models/ordinal.py`: la decisión no cambia y la segunda clase más probable siempre
es vecina de la primera.""")
nb.code(r'''def calibrated(model, X, T):
    return cal.calibrated(model.predict_proba(X), T)

CAL = {}
for name, mdl in [('Random Forest', rf), ('XGBoost', xg)]:
    p_raw = mdl.predict_proba(Xva)
    T = cal.temperature_scale(np.log(np.clip(p_raw, 1e-9, 1)), yva)
    p_cal = calibrated(mdl, Xva, T)
    thr = cal.pick_threshold(yva, p_cal, max_risk=0.05)
    CAL[name] = {'T': T, 'threshold': thr}
    print(f"{name:14s} T={T:.2f} | ECE val: {cal.ece(yva,p_raw):.4f} → {cal.ece(yva,p_cal):.4f} "
          f"| umbral(riesgo≤5%)={thr:.2f} | Brier {cal.brier(yva,p_raw):.4f} → {cal.brier(yva,p_cal):.4f}")
print("\n(La ECE de validación posterior a calibrar es optimista porque T se ajustó ahí; la ECE honesta se mide en test en la Fase 5.)")''')

nb.md(r"""## 6. Curva de aprendizaje y diagnóstico de sobreajuste
Se entrena XGBoost con fracciones crecientes de los **grupos** de entrenamiento y se
compara el F1 de entrenamiento con el de validación. Una brecha grande que no se cierra
indica varianza (más datos ayudarían); curvas que convergen bajas indican sesgo.""")
nb.code(r'''rng = np.random.RandomState(SEED)
groups = np.unique(gb); rng.shuffle(groups)
fracs = [0.25, 0.5, 1.0] if SMOKE else [0.2, 0.4, 0.6, 0.8, 1.0]
lc = []
for f in fracs:
    gsel = set(groups[:max(3, int(round(f * len(groups))))])
    msk = np.array([g in gsel for g in gb])
    est = clone(xg_c.estimator).set_params(**xg_c.best_params).fit(Xb[msk], yb[msk], sample_weight=compute_sample_weight('balanced', yb[msk]))
    lc.append({'fracción': f, 'n': int(msk.sum()),
               'F1 train': f1_score(yb[msk], est.predict(Xb[msk]), average='macro'),
               'F1 val': f1_score(yva, est.predict(Xva), average='macro')})
lc = pd.DataFrame(lc); print(lc.round(4).to_string(index=False))
fig, ax = plt.subplots(figsize=(5.5, 3.8))
ax.plot(lc['n'], lc['F1 train'], 'o-', label='entrenamiento'); ax.plot(lc['n'], lc['F1 val'], 's-', label='validación')
ax.set_xlabel('imágenes de entrenamiento'); ax.set_ylabel('F1-macro'); ax.set_title('Curva de aprendizaje (XGBoost)'); ax.legend()
plt.tight_layout(); plt.savefig(FIGURES_DIR / "fase4_curva_aprendizaje_xgb.pdf", bbox_inches="tight"); plt.show()
lc.to_csv(MODELS_DIR / "learning_curve_xgb.csv", index=False)''')

nb.md(r"""## 7. Importancia de las familias de características (permutación en validación)
La importancia por impureza favorece variables continuas; la de permutación mide
cuánto cae el F1 de validación al **barajar** una familia completa (3 repeticiones).""")
nb.code(r'''def perm_drop(model, X, y, cols, reps=3):
    base_f1 = f1_score(y, model.predict(X), average='macro'); drops = []
    for r in range(reps):
        Xp = X.copy(); idx = np.random.RandomState(SEED + r).permutation(len(X))
        Xp[:, cols] = X[idx][:, cols]
        drops.append(base_f1 - f1_score(y, model.predict(Xp), average='macro'))
    return float(np.mean(drops)), float(np.std(drops))
imp = {}
for name, mdl in [('Random Forest', rf), ('XGBoost', xg)]:
    imp[name] = {fam: perm_drop(mdl, Xva, yva, cols) for fam, cols in FAM.items()}
    print(name, {k: f"-{v[0]:.3f} ± {v[1]:.3f}" for k, v in imp[name].items()})
fig, ax = plt.subplots(figsize=(5.5, 3.6))
pd.DataFrame({m: {k: v[0] for k, v in d.items()} for m, d in imp.items()}).plot.bar(ax=ax, rot=0)
ax.set_ylabel('Caída del F1-macro al barajar'); ax.set_title('Importancia por permutación (validación)')
plt.tight_layout(); plt.savefig(FIGURES_DIR / "fase4_ml_importancia.pdf", bbox_inches="tight"); plt.show()''')

nb.md(r"""### 7.1 Ablación: cada familia por sí sola
La permutación dice cuánto usa el modelo cada familia; reentrenar con una sola dice
cuánta información contiene.""")
nb.code(r'''alone = []
for fam, cols in FAM.items():
    est = quick_model().fit(Xb[:, cols], yb, sample_weight=wb)
    alone.append({'familia': fam, 'columnas': len(cols), 'F1 val': f1_score(yva, est.predict(Xva[:, cols]), average='macro')})
alone = pd.DataFrame(alone); print(alone.round(4).to_string(index=False))
alone.to_csv(MODELS_DIR / "family_ablation.csv", index=False)''')

nb.md(r"""### 7.2 Reconocimiento de la fruta y rechazo de frutas desconocidas
Un clasificador que solo conoce seis frutas siempre responde una de ellas: un limón
saldría como lima o como naranja, y su calidad no tendría sentido. Se
comparan dos opciones sobre los mismos rasgos (MobileNetV2 congelada):

* **solo umbral**: rechazar si la probabilidad máxima es baja;
* **clase "otra" más umbral**: entrenar además con frutas ajenas al proyecto
  (*outlier exposure*, Hendrycks et al., 2019).

Sea $p_k(x)$ la probabilidad de la fruta $k$ entre las $K$ conocidas. Se rechaza $x$ si
$\max_{k \le K} p_k(x) < \tau$, con $\tau$ el percentil 5 de esa cantidad en validación, es decir,
se acepta el 95 % de las frutas conocidas. El rechazo se mide en **especies que no se
usaron para entrenar** (limón, pera, tomate, mango...). El control son variedades conocidas
de otro conjunto, como la manzana verde Granny Smith, que tampoco se usa para entrenar: si
se rechazara, el modelo estaría detectando el cambio de cámara y no la especie.

A las especies de Fruits-360, fotografiadas en estudio, se suman las de `data/public/`, tomadas
con celular y aisladas con el mismo segmentador que usa la aplicación.

Los datos se preparan con `python scripts/get_unknown_fruits.py`.""")
nb.code(r'''from src.config import CLEAN_REPORT, DATA_DIR, PROJECT_ROOT, PUBLIC_DIR
from src.data.io import IMAGE_EXTS
from src.data.public import clean_unknown
from src.models.fruit_id import Embedder, FruitRecognizer
embed = Embedder(weights=None if SMOKE else 'imagenet')
load_all = lambda paths: embed(load_image_rgb(p) for p in paths)
rows_tr = m_tr[base].reset_index(drop=True)
Ztr, Zva = load_all(rows_tr['abs_path']), load_all(m_va['abs_path'])

UNK = DATA_DIR / "external_unknown"
def folder(name):
    return sorted(p for p in (UNK / name).rglob('*') if p.suffix.lower() in IMAGE_EXTS) if (UNK / name).exists() else []
unk_tr, unk_te, seen_other, known_tr = (folder(n) for n in ('train', 'test', 'conocidas_test', 'conocidas_train'))
species = {p: p.parent.name for p in unk_te}
phone = clean_unknown(PUBLIC_DIR, PROJECT_ROOT, CLEAN_REPORT)
print("Especies ajenas con celular:", phone.groupby(['part', 'species']).size().to_dict() or "ninguna")
unk_tr = unk_tr + list(phone.loc[phone['part'] == 'train', 'abs_path'])
unk_te = unk_te + list(phone.loc[phone['part'] == 'test', 'abs_path'])
species.update({p: f"{s} (celular)" for p, s in zip(phone['abs_path'], phone['species'])})
Ztest = load_all(m_te['abs_path'])
Zutr, Zute, Zso = (load_all(f) if f else None for f in (unk_tr, unk_te, seen_other))
candidates = {'solo umbral': FruitRecognizer(embed).fit(Ztr, rows_tr['fruit'])}
if Zutr is not None:
    Zk, fk = Ztr, rows_tr['fruit'].values
    if known_tr:          # otra cámara para las mismas frutas
        Zk = np.concatenate([Ztr, load_all(known_tr)]); fk = np.concatenate([fk, [p.parent.parent.name for p in known_tr]])
    candidates['clase otra + umbral'] = FruitRecognizer(embed).fit(Zk, fk, Zutr)
report = []
for name, rec in candidates.items():
    rec.calibrate(Zva)
    fruit_te, conf_te = rec.scores(Ztest)
    row = {'opción': name, 'umbral': rec.threshold, 'exactitud de fruta (test)': float(np.mean(fruit_te == m_te['fruit'])),
           'conocidas aceptadas (test) %': 100 * float(np.mean(conf_te >= rec.threshold))}
    if Zso is not None:
        f_o, c_o = rec.scores(Zso); real = np.array([p.parent.parent.name for p in seen_other])
        row['variedades nuevas bien reconocidas %'] = 100 * float(np.mean((c_o >= rec.threshold) & (f_o == real)))
    if Zute is not None: row['especies no vistas rechazadas %'] = 100 * float(np.mean(rec.scores(Zute)[1] < rec.threshold))
    report.append(row)
report = pd.DataFrame(report); print(report.round(3).T.to_string(header=False))
report.to_csv(MODELS_DIR / "fruit_rejection.csv", index=False)
best_rec = candidates.get('clase otra + umbral', candidates['solo umbral'])
if Zute is not None:
    f_u, c_u = best_rec.scores(Zute)
    by_species = pd.DataFrame({'especie': [species[p] for p in unk_te], 'rechazada': c_u < best_rec.threshold, 'se parece a': f_u})
    print(by_species.groupby('especie').agg(n=('rechazada', 'size'), rechazo=('rechazada', 'mean'),
          parecida=('se parece a', lambda s: s.mode().iat[0])).round(2).to_string())
else:
    print("PENDIENTE: ejecute scripts/get_unknown_fruits.py para entrenar y medir el rechazo.")
joblib.dump(best_rec, MODELS_DIR / "fruit_model.pkl")
last = report.iloc[-1].to_dict()
json.dump({'threshold': best_rec.threshold, 'option': last.pop('opción'), 'metrics': last},
          open(MODELS_DIR / "fruit_config.json", "w"), indent=1, ensure_ascii=False)''')

nb.md(r"""### 7.2.1 Variedades sin ejemplos de todas las calidades
En FruitNet hay manzanas y naranjas verdes en buen estado, pero casi ninguna dañada. El
modelo puede aprender que lo verde es Premium. Se cuenta cuántas frutas distintas hay por
fruta, color y calidad; donde falta una calidad, la aplicación muestra el resultado solo
como orientación y pide revisión. La solución de fondo es fotografiar esas frutas dañadas.""")
nb.code(r'''from src.models.support import color_group, support_table, MIN_EXAMPLES
tr_all = m_tr[base]
colors = [color_group(load_image_rgb(p)) for p in tr_all['abs_path']]
SUPPORT = support_table(tr_all['fruit'], colors, tr_all['quality'], tr_all['group_id'])
print(f"Frutas distintas en entrenamiento (mínimo {MIN_EXAMPLES} por calidad):")
print(pd.DataFrame(SUPPORT).T.reindex(columns=QUALITY_CLASSES).fillna(0).astype(int).to_string())
json.dump(SUPPORT, open(MODELS_DIR / "support.json", "w"), indent=1, ensure_ascii=False)''')

nb.md(r"""## 7.3 Decisiones adicionales, comparadas en validación
Ninguna usa el test ni cambia el modelo ya elegido; muestran qué se habría ganado.
1. **La fruta en el modelo de calidad**: modelo global, global con la fruta en *one-hot*
   y un modelo por fruta.
2. **Pesos por celda fruta × calidad**, en lugar de solo por clase.
3. **Nitidez y color**: si el modelo acierta por la nitidez, igualarla en todas las fotos
   debe bajar el F1; *gray world* quita la dominante de color de la luz.
4. **CV anidada agrupada** con 3 semillas: estimación del procedimiento completo de
   búsqueda, sin el optimismo de reportar el mejor punto de la rejilla. La búsqueda interna prueba 6
   combinaciones al azar de la rejilla para que el costo sea asumible.""")
nb.code(r'''fr_tr = m_tr.loc[base, 'fruit'].values; fr_va = m_va['fruit'].values
fruits = sorted(set(fr_tr))
onehot = lambda f: np.stack([(f == x) for x in fruits], 1).astype(np.float32)
f1m_va = lambda p: f1_score(yva, p, average='macro')

rows = [{'variante': 'global (referencia)', 'F1 val': f1m_va(quick_model().fit(Xb, yb, sample_weight=wb).predict(Xva))}]
m1 = quick_model().fit(np.hstack([Xb, onehot(fr_tr)]), yb, sample_weight=wb)
rows.append({'variante': 'global + fruta one-hot', 'F1 val': f1m_va(m1.predict(np.hstack([Xva, onehot(fr_va)])))})
per = np.full(len(yva), -1)
for f in fruits:
    a, b = fr_tr == f, fr_va == f
    classes = np.unique(yb[a])
    if not b.any(): continue
    if len(classes) == 1: per[b] = classes[0]; continue
    enc = np.searchsorted(classes, yb[a])
    est = quick_model().fit(Xb[a], enc, sample_weight=compute_sample_weight('balanced', enc))
    per[b] = classes[est.predict(Xva[b]).astype(int)]
rows.append({'variante': 'un modelo por fruta', 'F1 val': f1m_va(per)})
cell_f = np.array([f'{f}|{c}' for f, c in zip(fr_tr, yb)])
rows.append({'variante': 'pesos por celda fruta×calidad',
             'F1 val': f1m_va(quick_model().fit(Xb, yb, sample_weight=compute_sample_weight('balanced', cell_f)).predict(Xva))})

def gray_world(im):
    mean = im.reshape(-1, 3).mean(0)
    return np.clip(im * (mean.mean() / np.maximum(mean, 1)), 0, 255).astype(np.uint8)

def same_sharpness(im):
    small = cv2.resize(im, (64, 64), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (im.shape[1], im.shape[0]))

for name, fn in [('gray world', gray_world), ('nitidez igualada', same_sharpness)]:
    feats = lambda m: np.vstack([extract_features(fn(load_image_rgb(p)), KIND, VIEW) for p in m['abs_path']])
    est = quick_model().fit(feats(m_tr[base]), yb, sample_weight=wb)
    rows.append({'variante': name, 'F1 val': f1m_va(est.predict(feats(m_va)))})
extra_tab = pd.DataFrame(rows); print(extra_tab.round(4).to_string(index=False))
extra_tab.to_csv(MODELS_DIR / "design_variants_val.csv", index=False)''')

nb.code(r'''from sklearn.model_selection import RandomizedSearchCV
nested = []
for seed in ([SEED] if SMOKE else [SEED, SEED + 1, SEED + 2]):
    outer = StratifiedGroupKFold(3 if SMOKE else 5, shuffle=True, random_state=seed)
    for a, b in outer.split(Xb, yb, gb):
        n_iter = min(6, int(np.prod([len(v) for v in XGB_GRID.values()])))
        search = RandomizedSearchCV(clone(xg_c.estimator), XGB_GRID, n_iter=n_iter, random_state=seed,
                                    scoring='f1_macro', n_jobs=1,
                              cv=StratifiedGroupKFold(3, shuffle=True, random_state=seed))
        search.fit(Xb[a], yb[a], groups=gb[a], sample_weight=wb[a])
        nested.append({'semilla': seed, 'F1': f1_score(yb[b], search.predict(Xb[b]), average='macro')})
nested = pd.DataFrame(nested)
print(f"XGBoost, CV anidada agrupada: {nested.F1.mean():.4f} ± {nested.F1.std():.4f} ({len(nested)} pliegues)")
nested.to_csv(MODELS_DIR / "nested_cv.csv", index=False)''')

nb.md(r"""## 8. Evaluación final en test (una sola vez)
A partir de aquí no se vuelve a elegir nada. Se guardan las probabilidades de val y
test para que la Fase 5 evalúe sin reentrenar.""")
nb.code(r'''def pack(model, X, T=None):
    return calibrated(model, X, T) if T else model.predict_proba(X)
out = {
    'test_path': m_te['path'].values.astype(str), 'y_test': yte,
    'val_path': m_va['path'].values.astype(str), 'y_val': yva,
    'rf_val': rf.predict_proba(Xva), 'rf_test': rf.predict_proba(Xte),
    'xgb_val': xg.predict_proba(Xva), 'xgb_test': xg.predict_proba(Xte),
    'xgb_srcw_test': xg_src.predict_proba(Xte), 'xgb_srcw_val': xg_src.predict_proba(Xva),
    'rf_T': CAL['Random Forest']['T'], 'xgb_T': CAL['XGBoost']['T'],
    'external_path': (m_ex['path'].values if len(m_ex) else np.zeros(0)).astype(str), 'y_external': yex,
    'rf_external': rf.predict_proba(Xex) if len(m_ex) else np.zeros((0, 3)),
    'xgb_external': xg.predict_proba(Xex) if len(m_ex) else np.zeros((0, 3)),
    'features': KIND, 'view': VIEW,
}
np.savez(MODELS_DIR / "preds_ml.npz", **out)
for name, key in [('Random Forest', 'rf_test'), ('XGBoost', 'xgb_test'), ('XGBoost (pesos por fuente)', 'xgb_srcw_test')]:
    p = out[key].argmax(1)
    print(f"{name:28s} test: accuracy={np.mean(p==yte):.3f} | f1_macro={f1_score(yte,p,average='macro'):.3f}")''')

nb.md("## 9. Tiempos y latencia de inferencia del modelo real")
nb.code(r'''imgs = [load_image_rgb(p) for p in m_te['abs_path'].head(40 if SMOKE else 100)]
imgs = [i for i in imgs if i is not None]
lat_feat = latency_ms(lambda im: extract_features(im, KIND, VIEW), [(i,) for i in imgs])
feats = np.vstack([extract_features(i, KIND, VIEW) for i in imgs])
lat_xgb = latency_ms(lambda f: xg.predict_proba(f.reshape(1, -1)), [(f,) for f in feats])
lat_rf = latency_ms(lambda f: rf.predict_proba(f.reshape(1, -1)), [(f,) for f in feats])
print(f"Características: {lat_feat['median_ms']:.1f} ms | XGBoost: {lat_xgb['median_ms']:.2f} ms | Random Forest: {lat_rf['median_ms']:.1f} ms (mediana por imagen)")
TIMES.update({'latency_features': lat_feat, 'latency_xgb': lat_xgb, 'latency_rf': lat_rf})
TIMES['total_ml_s'] = float(sum(v for k, v in TIMES.items() if k.startswith(('tuning_', 'fit_')) and isinstance(v, float)))
json.dump(TIMES, open(MODELS_DIR / "ml_timing.json", "w"), indent=1)
print(f"Cómputo total de la fase ML ≈ {TIMES['total_ml_s']/60:.1f} min")''')

nb.md("## 10. Guardado")
nb.code(r'''joblib.dump(rf, MODELS_DIR / "random_forest.pkl"); joblib.dump(xg, MODELS_DIR / "xgboost.pkl")
joblib.dump(xg_src, MODELS_DIR / "xgboost_source_weighted.pkl")
best_ml = max([('Random Forest', rf), ('XGBoost', xg)], key=lambda t: f1_score(yva, t[1].predict(Xva), average='macro'))
joblib.dump(best_ml[1], MODELS_DIR / "best_quality_ml.pkl")
cfg = {'model': best_ml[0], 'variant': chosen_variant[best_ml[0]], 'temperature': CAL[best_ml[0]]['T'],
       'threshold': CAL[best_ml[0]]['threshold'], 'default_threshold': LOW_CONFIDENCE_THRESHOLD,
       'features': KIND, 'view': VIEW,
       'size_thresholds': list(load_size_thresholds()), 'selected_by': 'F1-macro de validación'}
json.dump(cfg, open(MODELS_DIR / "inference_config.json", "w"), indent=1, ensure_ascii=False)
print("Mejor ML (por validación):", best_ml[0], "| configuración de inferencia:", cfg)''')

nb.md(r"""## Resumen
- Hiperparámetros por **CV agrupada** (5 pliegues) con rangos reportados; alternativas (SVM, regresión logística) evaluadas.
- Efecto de Mixed decidido por **validación** con regla de parsimonia, no por el test.
- Calibración (temperatura) y umbral de abstención ajustados en validación.
- Curva de aprendizaje, importancia por permutación y latencia medida con el modelo real.
- Test evaluado **una vez**; probabilidades guardadas para la Fase 5.

**Siguiente:** Fase 4 (parte B) — CNN.""")

nb.write(OUT, timeout=43200)
