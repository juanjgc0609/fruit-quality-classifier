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
import xgboost as xgb

from src.config import (QUALITY_CLASSES, MODELS_DIR, FIGURES_DIR, SEED, CV_FOLDS,
                        LOW_CONFIDENCE_THRESHOLD)
from src.data.preprocessing import load_manifest, load_size_thresholds
from src.data.paths import load_image_rgb
from src.features.extract import build_feature_matrix, extract_features
from src.models.selection import Candidate, fit_candidates, pick_best
from src.models import calibration as cal
from src.models.profiling import latency_ms
TIMES = {}
N_HOG = 1764''')

nb.md("## 1. Características (HOG + HSV) alineadas con los manifests")
nb.code(r'''def load_split(split, name):
    m = load_manifest(split)
    X, y, keep = build_feature_matrix(m, name, return_keep=True)
    m = m[keep].reset_index(drop=True)
    assert len(m) == len(X) == len(y)
    return m, X, y

m_tr, Xtr, ytr = load_split('train', 'train')
m_va, Xva, yva = load_split('val', 'val')
m_te, Xte, yte = load_split('test', 'test')
is_mix = (m_tr['source'] == 'mixed_seg').values
print(f"train={len(m_tr)} (de ellos mixed_seg={is_mix.sum()}) | val={len(m_va)} | test={len(m_te)} | dims={Xtr.shape[1]}")''')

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
Xb, yb, gb = Xtr[base], ytr[base], m_tr.loc[base, 'group_id'].values
wb = compute_sample_weight('balanced', yb)

if SMOKE:
    RF_GRID  = {'n_estimators': [100], 'max_depth': [None], 'min_samples_split': [2]}
    XGB_GRID = {'learning_rate': [0.2], 'max_depth': [4], 'n_estimators': [100]}
    SVM_GRID = {'svc__C': [1.0]}; LR_GRID = {'logisticregression__C': [1.0]}
else:
    RF_GRID  = {'n_estimators': [200, 400], 'max_depth': [None, 20], 'min_samples_split': [2, 5]}
    XGB_GRID = {'learning_rate': [0.05, 0.1, 0.3], 'max_depth': [4, 6, 8], 'n_estimators': [200, 400]}
    SVM_GRID = {'svc__C': [1, 10, 100]}
    LR_GRID  = {'logisticregression__C': [0.01, 0.1, 1.0]}

print("Rangos de búsqueda:")
for n, g in [('Random Forest', RF_GRID), ('XGBoost', XGB_GRID), ('SVM RBF', SVM_GRID), ('Reg. logística', LR_GRID)]:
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
SVM RBF y regresión logística, con estandarización dentro de un `Pipeline` (sin fuga).
Si no superan a los finalistas en validación, la elección queda respaldada por datos.""")
nb.code(r'''alts = [
    Candidate('SVM RBF', make_pipeline(StandardScaler(), SVC(kernel='rbf', class_weight='balanced')), SVM_GRID, Xb, yb, groups=gb),
    Candidate('Reg. logística', make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced')), LR_GRID, Xb, yb, groups=gb),
]
for c in alts:
    t = time.time(); fit_candidates([c], Xva, yva, cv=CV_FOLDS); TIMES[f'tuning_{c.name}_s'] = time.time() - t
alt_table = pd.DataFrame([{'modelo': c.name, 'F1 CV agrupada': c.cv_f1, 'F1 val': c.val_f1,
                           'mejores hiperparámetros': c.best_params, 'tiempo (s)': TIMES[f'tuning_{c.name}_s']}
                          for c in cands + alts]).set_index('modelo')
print(alt_table.round(4).to_string())
alt_table.to_csv(MODELS_DIR / "ml_candidates_val.csv")''')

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
validación es ≤ 5 %. Ambos se guardan y los usa la aplicación.""")
nb.code(r'''def calibrated(model, X, T):
    p = np.clip(model.predict_proba(X), 1e-9, 1.0)
    z = np.log(p) / T; z -= z.max(1, keepdims=True)
    q = np.exp(z); return q / q.sum(1, keepdims=True)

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
    imp[name] = {'HOG (forma)': perm_drop(mdl, Xva, yva, np.arange(N_HOG)),
                 'Color HSV': perm_drop(mdl, Xva, yva, np.arange(N_HOG, Xva.shape[1]))}
    print(name, {k: f"-{v[0]:.3f} ± {v[1]:.3f}" for k, v in imp[name].items()})
fig, ax = plt.subplots(figsize=(5.5, 3.6))
pd.DataFrame({m: {k: v[0] for k, v in d.items()} for m, d in imp.items()}).plot.bar(ax=ax, rot=0)
ax.set_ylabel('Caída del F1-macro al barajar'); ax.set_title('Importancia por permutación (validación)')
plt.tight_layout(); plt.savefig(FIGURES_DIR / "fase4_ml_importancia.pdf", bbox_inches="tight"); plt.show()''')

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
}
np.savez(MODELS_DIR / "preds_ml.npz", **out)
for name, key in [('Random Forest', 'rf_test'), ('XGBoost', 'xgb_test'), ('XGBoost (pesos por fuente)', 'xgb_srcw_test')]:
    p = out[key].argmax(1)
    print(f"{name:28s} test: accuracy={np.mean(p==yte):.3f} | f1_macro={f1_score(yte,p,average='macro'):.3f}")''')

nb.md("## 9. Tiempos y latencia de inferencia del modelo real")
nb.code(r'''imgs = [load_image_rgb(p) for p in m_te['abs_path'].head(40 if SMOKE else 100)]
imgs = [i for i in imgs if i is not None]
lat_feat = latency_ms(lambda im: extract_features(im), [(i,) for i in imgs])
feats = np.vstack([extract_features(i) for i in imgs])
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

nb.write(OUT, timeout=14400)
