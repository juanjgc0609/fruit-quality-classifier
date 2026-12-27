"""Genera notebooks/5_evaluation/model_evaluation.ipynb (FRUIT_EXECUTE=1 para ejecutarlo)."""
from _nbtools import BOOT, NB, ROOT

OUT = ROOT / "notebooks/5_evaluation/model_evaluation.ipynb"
nb = NB()

nb.md(r"""# Fase 5 — Evaluación unificada
**Proyecto:** FruitVision — Clasificación de calidad y tamaño de frutas

---
Este notebook **no entrena nada** salvo el experimento *leave-one-source-out* (§7), que
reajusta XGBoost con hiperparámetros ya fijados. Lee las probabilidades guardadas por la
Fase 4 y evalúa los tres modelos sobre **el mismo test**, que se usa para informar, no
para elegir. Se responde, con evidencia, a lo que más se penalizó en los proyectos de
referencia:

| Pregunta | Sección |
|---|---|
| ¿Superan a una línea base y la diferencia entre modelos es real? | 2, 3 |
| ¿Cuánto cuesta el error más grave (Descarte aceptado como Premium)? | 4 |
| ¿Las probabilidades son confiables y funciona la abstención? | 5 |
| ¿Hay sobreajuste? | 6 |
| ¿Generaliza entre fuentes y frutas? | 7 |
| ¿Dónde y por qué falla? | 8 |
| ¿Qué tan bueno es el tamaño? | 9 |
| ¿Cumple latencia y criterios de aceptación? | 10, 11 |
| ¿Cómo se compara con la literatura? | 12 |

Al final se exporta `reports/figures/report_numbers.json`, de donde salen las cifras del informe.""")

nb.code(BOOT + r'''
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import json, time, joblib, collections
import numpy as np, pandas as pd, cv2
import matplotlib.pyplot as plt, seaborn as sns
sns.set_theme(style="whitegrid")
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score, cohen_kappa_score
from sklearn.base import clone
from sklearn.utils.class_weight import compute_sample_weight
import xgboost as xgb

from src.config import (QUALITY_CLASSES, SIZE_CLASSES, MODELS_DIR, FIGURES_DIR, PROCESSED_DIR,
                        ANNOTATIONS_DIR, TARGETS, COST_MATRIX, SEED, SEGMENT_FIX_POLARITY)
from src.data.preprocessing import load_manifest, load_size_thresholds
from src.data.identity import capture_family
from src.data.paths import load_image_rgb
from src.features.extract import build_feature_matrix
from src.models import calibration as cal
from src.models import metrics as M
from src.models import scale, freeze
from src.data.views import apply_view
R = {}                        # cifras que irán al informe
NB = 200 if SMOKE else 2000   # remuestreos bootstrap
K = len(QUALITY_CLASSES)
CFG = json.load(open(MODELS_DIR / "inference_config.json"))
KIND, VIEW = CFG.get('features', 'hog_hsv'), CFG.get('view', 'full')
CNN_CFG = json.load(open(MODELS_DIR / "cnn_inference.json"))
CNN_VIEW = CNN_CFG.get('view', 'full')
print(f"Representación elegida en la Fase 4: ML = ({KIND}, {VIEW}) | CNN = {CNN_VIEW}")''')

nb.md("## 0. Registro de apertura del conjunto de prueba")
nb.code(r'''versions = freeze.record_test_opening(
    MODELS_DIR / "test_log.json",
    [PROCESSED_DIR / f"manifest_{s}.csv" for s in ('train', 'val', 'test', 'external')],
    [MODELS_DIR / f for f in ('random_forest.pkl', 'xgboost.pkl', 'cnn_quality.keras')])
R['test_openings_model_versions'] = versions
print("Primera evaluación de esta partición." if versions == 1 else
      f"ADVERTENCIA: {versions} versiones de modelos ya se evaluaron sobre esta partición; el test dejó de ser ciego.")''')

nb.md("## 1. Carga y alineación de predicciones")
nb.code(r'''ml = np.load(MODELS_DIR / "preds_ml.npz", allow_pickle=True)
cn = np.load(MODELS_DIR / "preds_cnn.npz", allow_pickle=True)
common = [p for p in ml['test_path'] if p in set(cn['test_path'])]
ix_ml = {p: i for i, p in enumerate(ml['test_path'])}; ix_cn = {p: i for i, p in enumerate(cn['test_path'])}
a = np.array([ix_ml[p] for p in common]); b = np.array([ix_cn[p] for p in common])
assert (ml['y_test'][a] == cn['y_test'][b]).all(), "Las etiquetas de test no coinciden entre modelos"
y = ml['y_test'][a]
te = load_manifest('test').set_index('path').loc[common].reset_index()
P = {'Random Forest': ml['rf_test'][a], 'XGBoost': ml['xgb_test'][a], 'CNN': cn['cnn_test'][b]}
P_extra = {'XGBoost (pesos por fuente)': ml['xgb_srcw_test'][a]}
T_cal = {'Random Forest': float(ml['rf_T']), 'XGBoost': float(ml['xgb_T']), 'CNN': float(cn['cnn_T'])}
temperature = cal.calibrated     # temperatura y proyección ordinal, como en la aplicación
P_extra['Ensamble (promedio)'] = np.mean([temperature(v, T_cal[k]) for k, v in P.items()], axis=0)
pred = {k: v.argmax(1) for k, v in {**P, **P_extra}.items()}
groups = te['group_id'].values
print(f"Test alineado: n={len(y)} | fuentes: {te['source'].value_counts().to_dict()} | grupos: {len(np.unique(groups))}")

# Mejor modelo elegido con VALIDACIÓN (no con el test)
val_f1 = {'Random Forest': f1_score(ml['y_val'], ml['rf_val'].argmax(1), average='macro'),
          'XGBoost': f1_score(ml['y_val'], ml['xgb_val'].argmax(1), average='macro'),
          'CNN': f1_score(cn['y_val'], cn['cnn_val'].argmax(1), average='macro')}
BEST = max(val_f1, key=val_f1.get)
print("F1 de validación:", {k: round(v, 4) for k, v in val_f1.items()}, "→ modelo elegido para el informe:", BEST)
R['best_model'] = BEST; R['val_f1'] = val_f1; R['n_test'] = int(len(y)); R['n_groups_test'] = int(len(np.unique(groups)))''')

nb.md(r"""## 2. Comparación con líneas base e intervalos de confianza
Los intervalos se obtienen por *bootstrap* sobre **grupos** de casi-duplicados (remuestrear
imágenes sueltas subestimaría la incertidumbre).""")
nb.code(r'''ytr_all = np.load(PROCESSED_DIR / "y_train.npy")
maj = int(np.bincount(ytr_all).argmax())
rng = np.random.RandomState(SEED)
base_pred = {'Clase mayoritaria': np.full(len(y), maj),
             'Azar estratificado': rng.choice(K, size=len(y), p=np.bincount(ytr_all) / len(ytr_all))}
acc = lambda t, p: float(np.mean(t == p)); f1m = lambda t, p: float(f1_score(t, p, average='macro', labels=list(range(K))))
rows = []
for name, p in {**base_pred, **pred}.items():
    lo_a, hi_a = M.bootstrap_ci(y, p, acc, n_boot=NB, groups=groups)
    lo_f, hi_f = M.bootstrap_ci(y, p, f1m, n_boot=NB, groups=groups)
    rows.append({'modelo': name, 'accuracy': acc(y, p), 'IC95 acc': f"[{lo_a:.3f}, {hi_a:.3f}]",
                 'F1-macro': f1m(y, p), 'IC95 F1': f"[{lo_f:.3f}, {hi_f:.3f}]"})
tab = pd.DataFrame(rows).set_index('modelo'); print(tab.round(3).to_string())
R['table'] = {r['modelo']: {'accuracy': r['accuracy'], 'f1_macro': r['F1-macro'], 'ci_acc': r['IC95 acc'], 'ci_f1': r['IC95 F1']} for r in rows}''')

nb.md(r"""## 3. ¿La diferencia entre modelos es real?
McNemar exacto (errores discordantes) y diferencia de F1-macro con IC bootstrap pareado
por grupos. Si el IC incluye 0, **no se puede afirmar** que un modelo sea mejor.""")
nb.code(r'''pairs = [('XGBoost', 'Random Forest'), ('XGBoost', 'CNN'), ('Random Forest', 'CNN')]
rows = []
for a_, b_ in pairs:
    mc = M.mcnemar_exact(y, pred[a_], pred[b_])
    pb = M.paired_bootstrap_diff(y, pred[a_], pred[b_], f1m, n_boot=NB, groups=groups)
    rows.append({'A vs B': f"{a_} vs {b_}", 'ΔF1 (A−B)': pb['diff'], 'IC95 Δ': f"[{pb['ci'][0]:+.3f}, {pb['ci'][1]:+.3f}]",
                 'McNemar b': mc['b'], 'McNemar c': mc['c'], 'p (McNemar)': mc['p_value'], 'diferencia significativa': pb['significant']})
pair_tab = pd.DataFrame(rows).set_index('A vs B'); pair_tab['p ajustado (Holm)'] = M.holm(pair_tab['p (McNemar)']); print(pair_tab.round(4).to_string())
R['pairs'] = pair_tab.reset_index().to_dict('records')''')

nb.md("## 4. Errores por clase, matrices de confusión y costo")
nb.code(r'''S = {k: M.summary(y, p) for k, p in pred.items()}
for k in P:
    s = S[k]
    print(f"=== {k} ===")
    print(pd.DataFrame({'precisión': s['precision'], 'recall': s['recall'], 'F1': s['f1']}).round(3).to_string())
cm_best = S[BEST]['confusion']
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for a_, k in zip(ax, P):
    cm = S[k]['confusion']; sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=a_,
        xticklabels=QUALITY_CLASSES, yticklabels=QUALITY_CLASSES); a_.set_title(k); a_.set_xlabel('Predicha'); a_.set_ylabel('Real')
plt.tight_layout(); plt.savefig(FIGURES_DIR / "fase5_confusion.pdf", bbox_inches="tight"); plt.show()
fig, a_ = plt.subplots(figsize=(4.2, 3.6))
sns.heatmap(cm_best, annot=True, fmt='d', cmap='Blues', cbar=False, ax=a_, xticklabels=QUALITY_CLASSES, yticklabels=QUALITY_CLASSES)
a_.set_xlabel('Predicha'); a_.set_ylabel('Real'); a_.set_title(f'{BEST}')
plt.tight_layout(); plt.savefig(FIGURES_DIR / "fig_cm_best.pdf", bbox_inches="tight"); plt.show()''')

nb.code(r'''cm = cm_best; n_desc = int(cm[2].sum())
k_bad = int(cm[2, 0]); lo, hi = M.clopper_pearson(k_bad, n_desc)
adj = int(cm[0, 1] + cm[1, 0] + cm[1, 2] + cm[2, 1]); errs = int(cm.sum() - np.trace(cm))
print(f"[{BEST}] errores: {errs}/{int(cm.sum())} | entre clases vecinas: {adj} ({100*adj/max(errs,1):.0f}%) | no vecinas: {errs-adj}")
print(f"Descarte aceptado como Premium: {k_bad}/{n_desc} = {100*k_bad/n_desc:.1f}% (IC95 exacto {100*lo:.1f}–{100*hi:.1f}%)")
print(f"Recall de Descarte: {S[BEST]['recall']['Descarte']:.3f} | costo esperado (matriz ilustrativa): {M.expected_cost(cm):.3f} | MAE ordinal: {M.ordinal_mae(y, pred[BEST]):.3f}")
R['best'] = {'confusion': cm.tolist(), 'errors': errs, 'adjacent_errors': adj, 'desc_as_premium': k_bad, 'n_desc': n_desc,
             'desc_as_premium_ci': [lo, hi], 'recall': S[BEST]['recall'], 'precision': S[BEST]['precision'], 'f1': S[BEST]['f1'],
             'expected_cost': M.expected_cost(cm), 'ordinal_mae': M.ordinal_mae(y, pred[BEST])}
R['per_model'] = {k: {'precision': v['precision'], 'recall': v['recall'], 'f1': v['f1'],
                      'cost': M.expected_cost(v['confusion']), 'ordinal_mae': M.ordinal_mae(y, pred[k])} for k, v in S.items()}''')

nb.md(r"""### 4.1 Métricas complementarias, error crítico y vista binaria
Exactitud balanceada, MCC, kappa cuadrático (las clases son ordinales) y AUC uno contra el
resto. El error crítico es un Descarte vendido como Premium o Estándar. La vista binaria
responde a la pregunta operativa «¿sirve de primer filtro para retirar lo dañado?».""")
nb.code(r'''rows = []
for name, p in pred.items():
    proba = {**P, **P_extra}[name]
    bad = y == 2
    k_acc = int(np.sum(bad & (p != 2))); lo, hi = M.wilson_interval(k_acc, int(bad.sum()))
    rows.append({'modelo': name, **M.extended_summary(y, p, proba), 'Descarte aceptado': k_acc,
                 'IC95 Wilson': f"[{lo:.3f}, {hi:.3f}]",
                 'recall dañado (binario)': float(np.mean(p[bad] == 2)) if bad.any() else float('nan'),
                 'sanas retiradas': float(np.mean(p[~bad] == 2))})
ext = pd.DataFrame(rows).set_index('modelo'); print(ext.round(3).to_string())
R['extended'] = ext.reset_index().to_dict('records')''')

nb.md(r"""### 4.2 Regla de decisión: máxima probabilidad frente a mínimo costo esperado
La regla de Bayes elige $\\hat y=\\arg\\min_j\\sum_k P(k\\mid x)\\,C_{kj}$ con probabilidades
calibradas. La matriz $C$ es ilustrativa: debe fijarla quien vende.""")
nb.code(r'''val_proba = {'Random Forest': (ml['rf_val'], ml['y_val']), 'XGBoost': (ml['xgb_val'], ml['y_val']),
             'CNN': (cn['cnn_val'], cn['y_val'])}
rows = []
for name, (pv_, yv_) in val_proba.items():
    for split, proba, yy in [('val', temperature(pv_, T_cal[name]), yv_), ('test', temperature(P[name], T_cal[name]), y)]:
        for rule, dec in [('máxima probabilidad', proba.argmax(1)), ('mínimo costo', M.min_cost_decision(proba))]:
            cm_ = M.confusion(yy, dec)
            rows.append({'modelo': name, 'conjunto': split, 'regla': rule, 'F1-macro': f1m(yy, dec),
                         'costo esperado': M.expected_cost(cm_), 'Descarte→Premium': int(cm_[2, 0])})
rules = pd.DataFrame(rows); print(rules.round(3).to_string(index=False))
R['decision_rules'] = rules.to_dict('records')''')

nb.md(r"""### 4.3 Coherencia ordinal
Para una fruta Premium la segunda opción debe ser Estándar, no Descarte. Se cuenta cuántas
predicciones de cada modelo violan ese orden antes de la proyección, y se comprueba que
después no queda ninguna. La red usa un modelo de umbrales acumulados que lo garantiza por
construcción (separación entre umbrales de al menos $2\ln 2$; demostración en
`src/models/ordinal.py`). El kappa cuadrático y el error absoluto medio penalizan más los
errores de dos niveles.""")
nb.code(r'''from src.models.ordinal import is_unimodal
rows = []
for name in P:
    after = temperature(P[name], T_cal[name])
    rows.append({'modelo': name, 'incoherentes antes %': 100 * float(np.mean(~is_unimodal(P[name]))),
                 'incoherentes después %': 100 * float(np.mean(~is_unimodal(after))),
                 'decisiones que cambian': int(np.sum(after.argmax(1) != P[name].argmax(1))),
                 'errores de dos niveles': int(np.sum(np.abs(after.argmax(1) - y) == 2)),
                 'kappa cuadrático': float(cohen_kappa_score(y, after.argmax(1), weights='quadratic')),
                 'MAE ordinal': M.ordinal_mae(y, after.argmax(1))})
order_tab = pd.DataFrame(rows).set_index('modelo'); print(order_tab.round(3).to_string())
R['ordinal'] = order_tab.reset_index().to_dict('records')''')

nb.md(r"""### 4.4 ¿Depende la decisión de los costos supuestos?
La matriz de costos es un supuesto. Se varía el costo de aceptar un Descarte como Premium
y se observa cuánto cambia la decisión; si cambia poco, el supuesto importa poco.""")
nb.code(r'''rows = []
pb_ = temperature(P[BEST], T_cal[BEST])
for c in (2, 5, 10, 20, 50):
    W = np.array(COST_MATRIX, float); W[2] = [c, c / 2, 0]
    d_ = M.min_cost_decision(pb_, W); cm_ = M.confusion(y, d_)
    rows.append({'costo Descarte→Premium': c, 'F1-macro': f1m(y, d_), 'Descarte→Premium': int(cm_[2, 0]),
                 'Descarte aceptado': int(cm_[2, :2].sum()), 'sanas retiradas': int(cm_[:2, 2].sum()),
                 'decisiones distintas del argmax %': 100 * float(np.mean(d_ != pb_.argmax(1)))})
sens = pd.DataFrame(rows); print(sens.round(3).to_string(index=False)); R['cost_sensitivity'] = sens.to_dict('records')''')

nb.md(r"""## 5. Calibración y abstención
Se evalúa en **test** con la temperatura y el umbral ajustados en **validación**. El
sistema se abstiene ("No seguro") cuando la confianza calibrada es menor que el umbral.""")
nb.code(r'''cfg = json.load(open(MODELS_DIR / "inference_config.json"))
temp = cal.calibrated
Pc = {k: temp(v, T_cal[k]) for k, v in P.items()}
rows = [{'modelo': k, 'ECE sin calibrar': cal.ece(y, P[k]), 'ECE calibrada': cal.ece(y, Pc[k]),
         'Brier sin calibrar': cal.brier(y, P[k]), 'Brier calibrada': cal.brier(y, Pc[k]), 'T': T_cal[k]} for k in P]
cal_tab = pd.DataFrame(rows).set_index('modelo'); print(cal_tab.round(4).to_string())
R['calibration'] = cal_tab.reset_index().to_dict('records')

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
rb = cal.reliability_bins(y, Pc[BEST], 10); ax[0].plot([0, 1], [0, 1], 'k--', lw=1)
ax[0].plot(rb['conf'], rb['acc'], 'o-'); ax[0].set_xlabel('confianza'); ax[0].set_ylabel('exactitud'); ax[0].set_title(f'Diagrama de confiabilidad ({BEST}, calibrada)')
rc = cal.risk_coverage(y, Pc[BEST]); ax[1].plot(rc['coverage'], rc['risk'], '-')
# Umbral del modelo evaluado, siempre ajustado en SU validación
pval, yv = {'Random Forest': (ml['rf_val'], ml['y_val']), 'XGBoost': (ml['xgb_val'], ml['y_val']),
            'CNN': (cn['cnn_val'], cn['y_val'])}[BEST]
thr = cal.pick_threshold(yv, temp(pval, T_cal[BEST]), 0.05)
ax[1].set_xlabel('cobertura (fracción que se clasifica)'); ax[1].set_ylabel('error sobre lo clasificado'); ax[1].set_title('Riesgo–cobertura')
plt.tight_layout(); plt.savefig(FIGURES_DIR / "fase5_calibracion.pdf", bbox_inches="tight"); plt.show()

conf = Pc[BEST].max(1); accepted = conf >= thr; pb = Pc[BEST].argmax(1)
cov = float(accepted.mean()); acc_acc = float(np.mean(pb[accepted] == y[accepted]))
desc = y == 2; bad_acc = int(np.sum(desc & accepted & (pb == 0)))
print(f"\nUmbral (elegido en validación, riesgo≤5%): {thr:.2f}")
print(f"Cobertura: {100*cov:.1f}% | exactitud sobre lo aceptado: {acc_acc:.3f} (sin abstención: {np.mean(pb==y):.3f})")
print(f"Descarte aceptado como Premium: {int(np.sum(desc & (pb==0)))} sin abstención → {bad_acc} con abstención")
R['abstention'] = {'threshold': float(thr), 'coverage': cov, 'accuracy_accepted': acc_acc,
                   'desc_as_premium_without': int(np.sum(desc & (pb == 0))), 'desc_as_premium_with': bad_acc}''')

nb.md(r"""### 5.1 Abstención tal como la aplica la aplicación
La aplicación no se abstiene solo por confianza: también cuando no hay fruta, cuando no
reconoce la fruta, cuando faltan ejemplos de esa variedad o cuando los dos modelos
discrepan. Parte de la foto original, sin recortar, como la recibiría la aplicación. Se mide esa regla completa en test.""")
nb.code(r'''from src.app.inference import analyze, load_bundle, ML_NAME, CNN_NAME, UNSURE
from src.data.paths import load_image_rgb
app_b = load_bundle()
app_name = CNN_NAME if BEST == 'CNN' and app_b.cnn is not None else ML_NAME
T_app, thr_app = app_b.calib[app_name]
idx = np.arange(len(te)) if not SMOKE else np.arange(min(len(te), 60))
out = [analyze(load_image_rgb(te['original'].iloc[i]), app_name, app_b.ml, app_b.cnn, app_b.thresholds,
               min_confidence=thr_app, temperature=T_app, compare=app_b.cnn is not None, **app_b.options()) for i in idx]
acc_mask = np.array([a.quality != UNSURE for a in out])
dec = np.array([QUALITY_CLASSES.index(a.top_class) for a in out]); yt = y[idx]
app_rule = {'model': app_name, 'n': int(len(idx)), 'coverage': float(acc_mask.mean()),
            'accuracy_accepted': float(np.mean(dec[acc_mask] == yt[acc_mask])) if acc_mask.any() else float('nan'),
            'desc_as_premium': int(np.sum(acc_mask & (yt == 2) & (dec == 0))),
            'por_no_fruta': int(sum(a.no_fruit for a in out)), 'por_fruta_no_reconocida': int(sum(a.fruit_unknown for a in out)),
            'por_variedad_incompleta': int(sum(bool(a.missing) for a in out)),
            'por_desacuerdo': int(sum(a.disagreement for a in out))}
for k, v in app_rule.items(): print(f"{k:24s}: {v}")
R['abstention_app'] = app_rule''')

nb.md(r"""### 5.2 ¿Para qué sirve si una persona tiene que verificar?
Sirve si la persona solo revisa una parte. Se busca en **validación** el umbral de
confianza más bajo cuyo error, con 95 % de confianza, no pasa de $\alpha$: se recorren los
umbrales del más estricto al más permisivo y se para en el primero que incumple la cota
exacta de Clopper-Pearson. Cada grupo de tomas de una fruta cuenta una sola vez. Lo que
supera el umbral se decide sin revisión y lo demás va a la persona.

El umbral se fija en validación y se comprueba en test y en las fotos propias externas. La
garantía solo vale para fotos tomadas como las de validación: si en la prueba externa el
error supera $\alpha$, hay que recalibrar en el lugar de uso antes de automatizar.

Con cero errores hacen falta 59 frutas para certificar 5 % y 299 para certificar 1 %.""")
nb.code(r'''from src.models import selective as SEL
va_groups = load_manifest('val').set_index('path')['group_id']
val_paths = {'Random Forest': ml['val_path'], 'XGBoost': ml['val_path'], 'CNN': cn['val_path']}[BEST] if 'val_path' in ml.files else cn['val_path']
pv_c = temp(pval, T_cal[BEST])
gv = va_groups.reindex(val_paths).values if len(val_paths) == len(pv_c) else None
sets = {'test': (Pc[BEST], y)}
ye_ = ml['y_external']
if len(ye_):
    key = {'Random Forest': 'rf_external', 'XGBoost': 'xgb_external'}.get(BEST)
    if key: sets['externa'] = (temp(ml[key], T_cal[BEST]), ye_)
    else: sets['externa'] = (temp(cn['cnn_external'], T_cal[BEST]), cn['y_external'])
EVENTS = {'cualquier error': lambda p, t: p.argmax(1) != t,
          'Descarte aceptado': lambda p, t: (t == 2) & (p.argmax(1) != 2)}
rows = []
for event, wrong in EVENTS.items():
    for alpha in (0.10, 0.05, 0.02, 0.01):
        t_ = SEL.certified_threshold(pv_c.max(1), wrong(pv_c, yv), alpha=alpha, groups=gv)
        for split, (p_, t_true) in sets.items():
            rows.append({'garantía sobre': event, 'α': alpha, 'umbral': t_, 'conjunto': split,
                         **SEL.workload(p_.max(1), wrong(p_, t_true), t_)})
auto = pd.DataFrame(rows); print(auto.round(3).to_string(index=False))
print("umbral vacío: la validación no alcanza para garantizar ese nivel; todo iría a revisión.")
R['automation'] = auto.to_dict('records')''')

nb.md(r"""### 5.3 ¿El modelo coincide con una persona tanto como dos personas entre sí?
Dos personas etiquetan las mismas fotos sin ver la carpeta (`streamlit run
src/app/label.py`). Si el kappa cuadrático modelo-persona alcanza el kappa persona-persona,
el modelo se comporta como un evaluador más. Si no, la diferencia dice cuánto falta.""")
nb.code(r'''from itertools import combinations
raters = {p.stem[10:]: pd.read_csv(p).set_index('path')['calidad'].map(QUALITY_CLASSES.index)
          for p in sorted(ANNOTATIONS_DIR.glob('etiquetas_*.csv'))}
judge = {'modelo': pd.Series(Pc[BEST].argmax(1), index=te['path']), 'carpeta': pd.Series(y, index=te['path']), **raters}
rows = []
for a_, b_ in combinations(judge, 2):
    m_ = pd.concat([judge[a_], judge[b_]], axis=1, join='inner').dropna()
    if raters and {a_, b_} != {'modelo', 'carpeta'} and len(m_) >= 30:
        rows.append({'par': f"{a_} – {b_}", 'n': len(m_), 'acuerdo': float(np.mean(m_.iloc[:, 0] == m_.iloc[:, 1])),
                     'kappa cuadrático': float(cohen_kappa_score(m_.iloc[:, 0], m_.iloc[:, 1], weights='quadratic'))})
if rows:
    human = pd.DataFrame(rows); print(human.round(3).to_string(index=False)); R['human'] = human.to_dict('records')
else:
    print("PENDIENTE: faltan las etiquetas de dos personas sobre el conjunto de prueba."); R['human'] = None''')

nb.md(r"""## 6. Sobreajuste
Se compara entrenamiento, validación y test. El F1 de entrenamiento se obtiene con los
modelos guardados sobre las características/imágenes de train (los recortes de Mixed
se incluyen si el modelo los usó).""")
nb.code(r'''Xtr_f, ytr_f = build_feature_matrix(load_manifest('train'), 'train', kind=KIND, view=VIEW)
Xva_f, yva_f = build_feature_matrix(load_manifest('val'), 'val', kind=KIND, view=VIEW)
rows = []
for name, f in [('Random Forest', 'random_forest.pkl'), ('XGBoost', 'xgboost.pkl')]:
    mdl = joblib.load(MODELS_DIR / f)
    rows.append({'modelo': name, 'F1 train': f1m(ytr_f, mdl.predict(Xtr_f)), 'F1 val': f1m(yva_f, mdl.predict(Xva_f)),
                 'F1 test': f1m(y, pred[name])})
hist = json.load(open(MODELS_DIR / "cnn_history.json")); be = int(np.argmin(hist['val_loss']))
tcnn = json.load(open(MODELS_DIR / "cnn_timing.json"))
rows.append({'modelo': 'CNN', 'F1 train': float(cn['cnn_train_f1']), 'F1 val': val_f1['CNN'], 'F1 test': f1m(y, pred['CNN'])})
over = pd.DataFrame(rows).set_index('modelo'); over['brecha train−val'] = over['F1 train'] - over['F1 val']
print(over.round(4).to_string())
print(f"\nCNN (época {be+1}): exactitud train {hist['accuracy'][be]:.4f} | val {hist['val_accuracy'][be]:.4f} | "
      f"pérdida train {hist['loss'][be]:.4f} | val {hist['val_loss'][be]:.4f}")
print("Un F1 de entrenamiento ≈ 1,0 en árboles es esperable; lo relevante es la brecha con validación y que test ≈ validación.")
R['overfit'] = {'table': over.reset_index().to_dict('records'),
                'cnn': {'epoch': be + 1, 'acc_train': hist['accuracy'][be], 'acc_val': hist['val_accuracy'][be],
                        'loss_train': hist['loss'][be], 'loss_val': hist['val_loss'][be]}}''')

nb.md(r"""## 7. Generalización entre fuentes y frutas (*domain shift*)
### 7.1 Desempeño por fuente y por clase
Las celdas pequeñas se marcan: con pocos casos, el recall no es concluyente.""")
nb.code(r'''rows = []
SOURCES = sorted(set(te['source']) - {'mixed_seg'})
for src in SOURCES:
    m = (te['source'] == src).values
    for cls_i, cls in enumerate(QUALITY_CLASSES):
        mm = m & (y == cls_i)
        n = int(mm.sum())
        row = {'fuente': src, 'clase': cls, 'n': n}
        for k in P: row[f'recall {k}'] = float(np.mean(pred[k][mm] == cls_i)) if n else float('nan')
        rows.append(row)
by_sc = pd.DataFrame(rows); by_sc['aviso'] = np.where(by_sc['n'] < 30, 'n<30: no concluyente', '')
print(by_sc.round(3).to_string(index=False))
rows = []
for src in SOURCES:
    m = (te['source'] == src).values
    rows.append({'fuente': src, 'n': int(m.sum()), **{f'F1 {k}': f1m(y[m], pred[k][m]) for k in P}, **{f'acc {k}': acc(y[m], pred[k][m]) for k in P}})
by_src = pd.DataFrame(rows).set_index('fuente'); print("\n", by_src.round(3).to_string())
R['by_source'] = by_src.reset_index().to_dict('records'); R['by_source_class'] = by_sc.to_dict('records')

# Forma de adquisición: si el acierto depende de ella, el modelo aprendió cómo se tomó la foto.
fam = te['path'].map(capture_family)
rows = [{'familia': f, 'n': int((fam == f).sum()), **{f'n {c}': int(((fam == f).values & (y == i)).sum()) for i, c in enumerate(QUALITY_CLASSES)},
         **{f'acc {k}': float(np.mean(pred[k][(fam == f).values] == y[(fam == f).values])) for k in P}} for f in sorted(set(fam))]
by_fam = pd.DataFrame(rows); print("\n", by_fam.round(3).to_string(index=False))
R['by_family'] = by_fam.to_dict('records')''')

nb.md(r"""### 7.2 Experimento *leave-one-source-out*
Dos pruebas sobre val y test: entrenar con **una** sola fuente, y entrenar con **todas
menos una** y evaluar en la que quedó fuera. Si el desempeño cae, el modelo aprendió rasgos de la fuente y no solo la calidad.""")
nb.code(r'''mtr = load_manifest('train'); mva = load_manifest('val'); mte = load_manifest('test')
Xte_f, yte_f, kte = build_feature_matrix(mte, 'test', return_keep=True, kind=KIND, view=VIEW)
Xtr_f, ytr_f, ktr = build_feature_matrix(mtr, 'train', return_keep=True, kind=KIND, view=VIEW)
Xva_f, yva_f, kva = build_feature_matrix(mva, 'val', return_keep=True, kind=KIND, view=VIEW)
mtr, mva, mte = mtr[ktr].reset_index(drop=True), mva[kva].reset_index(drop=True), mte[kte].reset_index(drop=True)
proto = joblib.load(MODELS_DIR / "xgboost.pkl")
par = {k: v for k, v in proto.get_params().items() if v is not None}

def fit_on(m):
    """XGBoost con los hiperparámetros ya fijados; admite que falte alguna clase."""
    classes, code = np.unique(ytr_f[m], return_inverse=True)
    w = compute_sample_weight('balanced', code)
    mdl = xgb.XGBClassifier(**{k: v for k, v in par.items() if k not in ('objective', 'num_class')}).fit(Xtr_f[m], code, sample_weight=w)
    return lambda X: classes[mdl.predict(X).astype(int)]

src_tr_ = mtr['source'].values
Xev, yev = np.vstack([Xva_f, Xte_f]), np.concatenate([yva_f, yte_f]); src_ev = np.concatenate([mva['source'], mte['source']])
names_ = [s for s in sorted(set(src_ev)) if (src_ev == s).sum() >= 10]
plans = [(f"solo {s}", src_tr_ == s) for s in names_] + [(f"todas menos {s}", src_tr_ != s) for s in names_]
rows = []
for label, m in plans:
    if len(np.unique(ytr_f[m])) < 2: continue
    predict_ = fit_on(m)
    for tgt in names_:
        if label.startswith('todas') and not label.endswith(' ' + tgt): continue
        sel = src_ev == tgt; p_ = predict_(Xev[sel]); yy_ = yev[sel]
        rows.append({'entrena': label, 'evalúa en': tgt, 'n': int(sel.sum()), 'clases': len(set(yy_)),
                     'accuracy': acc(yy_, p_), 'F1-macro': f1m(yy_, p_),
                     **{f'recall {QUALITY_CLASSES[c]}': float(np.mean(p_[yy_ == c] == c)) for c in range(K) if (yy_ == c).any()}})
loso = pd.DataFrame(rows); print(loso.round(3).to_string(index=False))
R['loso'] = loso.to_dict('records')''')

nb.md(r"""### 7.3 ¿Se puede predecir la fuente a partir de las características?
Un clasificador que distingue Kaggle de propio con AUC cercano a 1 confirma que la
fuente es trivial de identificar: el riesgo de atajo existe y debe declararse.""")
nb.code(r'''src_tr = (mtr['source'] != 'propio').astype(int).values; src_te = (mte['source'] != 'propio').astype(int).values
keep_tr = (mtr['source'] != 'mixed_seg').values
dom = xgb.XGBClassifier(n_estimators=100 if SMOKE else 200, max_depth=4, tree_method='hist', n_jobs=-1, random_state=SEED)
dom.fit(Xtr_f[keep_tr], src_tr[keep_tr])
ok = (mte['source'] != 'mixed_seg').values
auc = float(roc_auc_score(src_te[ok], dom.predict_proba(Xte_f[ok])[:, 1]))
print(f"AUC para predecir la fuente (test): {auc:.3f}")
R['source_auc'] = auc''')

nb.md(r"""### 7.3.1 Prueba externa: fotos propias nunca vistas
Grupos de fotos propias apartados antes de entrenar. Es la estimación más cercana al uso
real; si cae respecto al test, la diferencia es cambio de dominio.""")
nb.code(r'''ye = ml['y_external']
if len(ye):
    ext_pred = {'Random Forest': ml['rf_external'].argmax(1), 'XGBoost': ml['xgb_external'].argmax(1)}
    ex_cnn = {p: i for i, p in enumerate(cn['external_path'])}
    assert all(p in ex_cnn for p in ml['external_path'])
    ext_pred['CNN'] = cn['cnn_external'][[ex_cnn[p] for p in ml['external_path']]].argmax(1)
    eg = load_manifest('external').set_index('path').loc[list(ml['external_path']), 'group_id'].values
    rows = []
    for name, p in ext_pred.items():
        lo, hi = M.bootstrap_ci(ye, p, acc, n_boot=NB, groups=eg)
        rows.append({'modelo': name, 'n': len(ye), 'accuracy': acc(ye, p), 'IC95': f"[{lo:.3f}, {hi:.3f}]",
                     'F1-macro': f1m(ye, p), 'brecha F1 test−externa': f1m(y, pred[name]) - f1m(ye, p),
                     **{f'n {c}': int((ye == i).sum()) for i, c in enumerate(QUALITY_CLASSES)}})
    external = pd.DataFrame(rows).set_index('modelo'); print(external.round(3).to_string())
    R['external'] = external.reset_index().to_dict('records')
else:
    print("PENDIENTE: no hay grupos de fotos propias reservados.")
    R['external'] = None''')

nb.md("### 7.4 Desempeño por fruta")
nb.code(r'''rows = []
for fr, g in te.groupby('fruit'):
    m = (te['fruit'] == fr).values
    rows.append({'fruta': fr, 'n': int(m.sum()), 'accuracy': acc(y[m], pred[BEST][m]),
                 'errores': int((y[m] != pred[BEST][m]).sum())})
by_fruit = pd.DataFrame(rows).set_index('fruta').sort_values('accuracy'); print(f"Modelo: {BEST}"); print(by_fruit.round(3).to_string())
R['by_fruit'] = by_fruit.reset_index().to_dict('records')''')

nb.md(r"""## 8. Análisis de errores
### 8.1 Confianza de aciertos y errores, y dependencia de la calidad de imagen""")
nb.code(r'''ok_mask = pred[BEST] == y
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].hist(conf[ok_mask], bins=20, alpha=.7, label='aciertos'); ax[0].hist(conf[~ok_mask], bins=20, alpha=.7, label='errores')
ax[0].axvline(thr, color='k', ls='--', label=f'umbral {thr:.2f}'); ax[0].set_xlabel('confianza calibrada'); ax[0].legend(); ax[0].set_title(f'Confianza ({BEST})')

def quality_stats(path):
    im = load_image_rgb(path)
    if im is None: return (np.nan, np.nan)
    g = cv2.cvtColor(cv2.resize(im, (256, 256)), cv2.COLOR_RGB2GRAY)
    return (float(cv2.Laplacian(g, cv2.CV_64F).var()), float(g.mean()))
qs = np.array([quality_stats(p) for p in te['abs_path']]); te['nitidez'], te['brillo'] = qs[:, 0], qs[:, 1]
te['error'] = ~ok_mask
for col in ['nitidez', 'brillo']:
    te[col + '_q'] = pd.qcut(te[col], 4, labels=['Q1 (bajo)', 'Q2', 'Q3', 'Q4 (alto)'], duplicates='drop')
t_n = te.groupby('nitidez_q', observed=True)['error'].agg(['mean', 'size']); t_b = te.groupby('brillo_q', observed=True)['error'].agg(['mean', 'size'])
t_n['mean'].plot.bar(ax=ax[1], rot=0, color='#c66'); ax[1].set_ylabel('tasa de error'); ax[1].set_title('Error según nitidez (cuartiles)')
plt.tight_layout(); plt.savefig(FIGURES_DIR / "fase5_error_confianza.pdf", bbox_inches="tight"); plt.show()
print("Tasa de error por nitidez:\n", t_n.round(3).to_string(), "\n\nTasa de error por brillo:\n", t_b.round(3).to_string())
R['errors_vs_quality'] = {'nitidez': t_n.reset_index().astype(str).to_dict('records'), 'brillo': t_b.reset_index().astype(str).to_dict('records')}''')

nb.md("### 8.2 Galería de los errores más confiados (con probabilidades)")
nb.code(r'''wrong = np.where(~ok_mask)[0]
wrong = wrong[np.argsort(-conf[wrong])][:8]
fig, axes = plt.subplots(2, 4, figsize=(14, 7.5))
for ax, i in zip(axes.flatten(), wrong):
    ax.imshow(load_image_rgb(te.loc[i, 'abs_path'])); ax.axis('off')
    pr = Pc[BEST][i]
    ax.set_title(f"{te.loc[i,'fruit']} ({te.loc[i,'source']})\nreal: {QUALITY_CLASSES[y[i]]} | pred: {QUALITY_CLASSES[pb[i]]}\n"
                 f"P=[{pr[0]:.2f}, {pr[1]:.2f}, {pr[2]:.2f}]", fontsize=9)
for ax in axes.flatten()[len(wrong):]: ax.axis('off')
plt.suptitle(f"Errores más confiados de {BEST}"); plt.tight_layout()
plt.savefig(FIGURES_DIR / "fase5_errores.pdf", bbox_inches="tight"); plt.show()
print("Interprete cada caso: ¿etiqueta dudosa? ¿fondo? ¿daño poco visible? Anote las causas en el informe (§Análisis de errores).")''')

nb.md(r"""### 8.3 Grad-CAM de la CNN en sus errores
Muestra qué región empuja la decisión. Si el calor cae sobre el fondo y no sobre la
fruta, la red está usando el contexto (atajo).""")
nb.code(r'''try:
    import tensorflow as tf
    from src.models.gradcam import gradcam
    from src.app.inference import cnn_input
    cnn = load_bundle().cnn or tf.keras.models.load_model(MODELS_DIR / "cnn_quality.keras")
    wr = np.where(pred['CNN'] != y)[0][:4]
    fig, axes = plt.subplots(2, max(len(wr), 1), figsize=(3.2 * max(len(wr), 1), 6.4), squeeze=False)
    for j, i in enumerate(wr):
        im = cnn_input(load_image_rgb(te.loc[i, 'abs_path']), cnn, CNN_VIEW)
        cam, k = gradcam(cnn, im); im = im / 255.0
        axes[0, j].imshow(im); axes[0, j].axis('off'); axes[0, j].set_title(f"real {QUALITY_CLASSES[y[i]]}\npred {QUALITY_CLASSES[k]}", fontsize=9)
        axes[1, j].imshow(im); axes[1, j].imshow(cam, cmap='jet', alpha=.45); axes[1, j].axis('off')
    plt.tight_layout(); plt.savefig(FIGURES_DIR / "fase5_gradcam.pdf", bbox_inches="tight"); plt.show()
except Exception as e:
    print("Grad-CAM no disponible:", repr(e))''')

nb.md(r"""### 8.4 Errores comunes a los tres modelos y plantilla de causas
Si los tres fallan en la misma foto, el problema suele estar en los datos (etiqueta dudosa,
daño no visible, segmentación) más que en el algoritmo.""")
nb.code(r'''wrong_all = np.logical_and.reduce([pred[k] != y for k in P])
any_wrong = np.logical_or.reduce([pred[k] != y for k in P])
print(f"Fallan los tres: {int(wrong_all.sum())} de {int(any_wrong.sum())} imágenes con algún error")
tax = te.loc[wrong_all, ['path', 'fruit', 'source', 'quality']].copy()
tax['causa'] = ''   # etiqueta | segmentación | daño sutil | fondo/luz | otra
path_c = ANNOTATIONS_DIR / "causas_error.csv"
if not path_c.exists():
    tax.to_csv(path_c, index=False); print(f"Plantilla creada: {path_c}")
causes = pd.read_csv(path_c).fillna('')
done = causes[causes['causa'] != '']
print(done['causa'].value_counts().to_string() if len(done) else "PENDIENTE: clasificar las causas a mano.")
R['common_errors'] = {'all_three': int(wrong_all.sum()), 'any': int(any_wrong.sum()),
                      'causes': done['causa'].value_counts().to_dict()}''')

nb.md(r"""### 8.5 ¿La respuesta cambia con alteraciones que no cambian la fruta?
Recompresión JPEG, media resolución, ±20 % de brillo y volteo sobre una muestra de test.""")
nb.code(r'''from src.app.inference import predict_quality, ML_NAME, CNN_NAME, load_bundle
bundle = load_bundle()
def variants(im):
    ok, enc = cv2.imencode('.jpg', cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 40])
    return {'JPEG 40': cv2.cvtColor(cv2.imdecode(enc, 1), cv2.COLOR_BGR2RGB),
            'media resolución': cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
            'brillo −20 %': np.clip(im * 0.8, 0, 255).astype(np.uint8),
            'brillo +20 %': np.clip(im * 1.2, 0, 255).astype(np.uint8),
            'volteo': np.ascontiguousarray(im[:, ::-1])}
sample = te.sample(min(20 if SMOKE else 150, len(te)), random_state=SEED)
flips = collections.defaultdict(list)
for path in sample['abs_path']:
    im = load_image_rgb(path)
    for name in (ML_NAME, CNN_NAME):
        args = dict(kind=bundle.kind, view=bundle.view, cnn_view=bundle.cnn_view)
        base_idx = predict_quality(im, name, bundle.ml, bundle.cnn, 1.0, **args)[0]
        for tag, v in variants(im).items():
            flips[(name, tag)].append(predict_quality(v, name, bundle.ml, bundle.cnn, 1.0, **args)[0] != base_idx)
rob = pd.DataFrame([{'modelo': m, 'alteración': t, '% que cambia': 100 * np.mean(v)} for (m, t), v in flips.items()])
print(rob.pivot(index='alteración', columns='modelo', values='% que cambia').round(1).to_string())
R['robustness'] = rob.to_dict('records')''')

nb.md(r"""## 9. Tamaño
El tamaño no lo predice un modelo: se **mide** (diámetro equivalente / diagonal) y se
discretiza con terciles de train. No hay una verdad física, así que se evalúa de tres
formas: (a) repetibilidad ante cambios de resolución y compresión (Fase 3), (b) su
relación con la calidad y la fuente, y (c) acuerdo con un etiquetado manual si existe.""")
nb.code(r'''ct = pd.crosstab(te['quality'], te['size']).reindex(index=QUALITY_CLASSES, columns=SIZE_CLASSES).fillna(0).astype(int)
v, chi2, dof, p = M.cramers_v(ct.values)
print(ct.to_string()); print(f"\nχ²({dof}) = {chi2:.1f}, p = {p:.1e}, V de Cramér = {v:.3f}")
print("→ el tamaño NO es independiente de la calidad" if p < 0.05 else "→ no se detecta asociación entre tamaño y calidad (α = 0,05)")
print("\nTamaño por fuente (%):"); print((100 * pd.crosstab(te['source'], te['size'], normalize='index')).round(1).reindex(columns=SIZE_CLASSES))
prep = json.load(open(FIGURES_DIR / "prep_summary.json"))
print("\nRobustez (Fase 3):", prep.get('size_robustness'))
R['size'] = {'crosstab': ct.to_dict(), 'chi2': chi2, 'dof': dof, 'p': p, 'cramers_v': v, 'robustness': prep.get('size_robustness'),
             'thresholds': prep.get('size_thresholds')}

path_t = ANNOTATIONS_DIR / "tamano_manual.csv"
if not path_t.exists():
    smp = pd.concat([g.sample(min(len(g), 20), random_state=SEED) for _, g in te.groupby('size')])
    out = smp[['path']].copy(); out['tamano_manual'] = ''; out.to_csv(path_t, index=False)
    print(f"\nPlantilla creada: {path_t}. Etiquete Pequeño/Mediano/Grande a ojo (sin ver el valor medido) y vuelva a ejecutar.")
man = pd.read_csv(path_t).fillna('').merge(te[['path', 'size']], on='path')
man = man[man['tamano_manual'].isin(SIZE_CLASSES)]
if len(man) >= 30:
    ordm = {c: i for i, c in enumerate(SIZE_CLASSES)}
    kw = cohen_kappa_score(man['tamano_manual'].map(ordm), man['size'].map(ordm), weights='quadratic')
    print(f"Acuerdo con etiquetado manual: n={len(man)}, exactitud={np.mean(man['tamano_manual']==man['size']):.3f}, kappa cuadrático={kw:.3f}")
    R['size']['manual'] = {'n': int(len(man)), 'accuracy': float(np.mean(man['tamano_manual'] == man['size'])), 'kappa_w': float(kw)}
else:
    print(f"\nPENDIENTE: etiquetado manual de tamaño ({len(man)} de 30 mínimos).")
    R['size']['manual'] = {'estado': 'pendiente'}''')

nb.md(r"""### 9.1 Repetibilidad entre tomas, casos límite y centímetros
Dos fotos del mismo grupo deberían dar el mismo tamaño. Las frutas a menos de un 3 % de un
umbral son ambiguas por construcción. Si existe `data/annotations/medidas_cm.csv`
(columnas `filename`, `objeto`, `diametro_cm`; fotos en `data/raw`, a distancia fija), se
estima el factor a centímetros y se valida dejando una fruta fuera.""")
nb.code(r'''alld = pd.concat([load_manifest(s) for s in ('train', 'val', 'test')], ignore_index=True)
alld = alld[alld['source'] != 'mixed_seg']
multi = alld.groupby('group_id').filter(lambda g: len(g) > 1)
if len(multi):
    cons = float((multi.groupby('group_id')['size'].nunique() == 1).mean())
    cvar = float(multi.groupby('group_id')['diameter_norm'].agg(lambda d: d.std() / d.mean()).median())
    print(f"Grupos con varias tomas: {multi['group_id'].nunique()} | misma clase en todas: {100*cons:.1f}% | CV mediano del diámetro: {100*cvar:.1f}%")
    R['size']['repeatability'] = {'groups': int(multi['group_id'].nunique()), 'same_class_pct': 100 * cons, 'median_cv_pct': 100 * cvar}
q33, q66 = load_size_thresholds()
near = np.minimum(np.abs(te['diameter_norm'] - q33) / q33, np.abs(te['diameter_norm'] - q66) / q66) < 0.03
print(f"Test a menos de 3 % de un umbral: {100*near.mean():.1f}%")
R['size']['near_threshold_pct'] = float(100 * near.mean())

path_cm = ANNOTATIONS_DIR / "medidas_cm.csv"
if path_cm.exists():
    from src.config import RAW_DIR
    from src.data.segmentation import segment_fruit
    med = pd.read_csv(path_cm)
    med['d'] = [segment_fruit(load_image_rgb((RAW_DIR / f).resolve()), fix_polarity=SEGMENT_FIX_POLARITY).diameter_norm
                for f in med['filename']]
    loo = scale.leave_one_object_out(med['d'], med['diametro_cm'], med['objeto'])
    k = scale.fit_factor(med['d'], med['diametro_cm'])
    json.dump({'cm_per_unit': k, **loo}, open(MODELS_DIR / "scale.json", "w"), indent=1)
    print(f"Factor k = {k:.2f} cm | error absoluto medio {loo['mae_cm']:.2f} cm | sesgo {loo['bias_cm']:+.2f} cm (n={loo['n']}, frutas={loo['objects']})")
    R['size']['cm'] = {'k': k, **loo}
else:
    print("PENDIENTE: no hay medidas con regla; el tamaño se reporta solo como relativo al encuadre.")
    R['size']['cm'] = {'estado': 'pendiente'}''')

nb.md(r"""## 10. Latencia de extremo a extremo con los modelos reales
Imagen → segmentación → características → modelo → decisión, medida con el mismo código
que usa la aplicación (`src.app.inference.analyze`).""")
nb.code(r'''from src.app.inference import analyze, ML_NAME, CNN_NAME
from src.models.profiling import latency_ms
thr_sz = load_size_thresholds()
ml_best = joblib.load(MODELS_DIR / "best_quality_ml.pkl")
imgs = [load_image_rgb(p) for p in te['original'].head(40 if SMOKE else 100)]; imgs = [i for i in imgs if i is not None]
lat = {'ML': latency_ms(lambda im: analyze(im, ML_NAME, ml_best, None, thr_sz, **bundle.options()), [(i,) for i in imgs])}
try:
    lat['CNN'] = latency_ms(lambda im: analyze(im, CNN_NAME, ml_best, cnn, thr_sz, **bundle.options()), [(i,) for i in imgs])
except Exception as e:
    print("CNN no medida:", repr(e))
for k, v in lat.items(): print(f"{k}: mediana {v['median_ms']:.1f} ms | p95 {v['p95_ms']:.1f} ms (n={v['n']}) — objetivo < {TARGETS['latency_ms']:.0f} ms")
tml = json.load(open(MODELS_DIR / "ml_timing.json"))
R['latency_e2e'] = lat; R['timing'] = {'ml': tml, 'cnn': tcnn}
tot_s = tml.get('total_ml_s', 0) + tcnn.get('train_total_s', 0)
from src.models.profiling import energy_kwh
lo_e, hi_e = energy_kwh(tot_s)
print(f"\nCómputo de entrenamiento total ≈ {tot_s/3600:.2f} h → energía estimada {lo_e:.3f}–{hi_e:.3f} kWh (potencia SUPUESTA de 45–100 W; no medida).")
R['energy'] = {'seconds': tot_s, 'kwh': [lo_e, hi_e], 'assumed_power_w': [45, 100]}''')

nb.md(r"""## 11. Criterios de aceptación definidos en la fase de negocio
Cada criterio se contrasta con el resultado medido (modelo elegido por validación).""")
nb.code(r'''lat_best = (lat.get('CNN') if BEST == 'CNN' else lat['ML'])['median_ms']
checks = [('Exactitud ≥ %.2f' % TARGETS['accuracy'], R['table'][BEST]['accuracy'], R['table'][BEST]['accuracy'] >= TARGETS['accuracy']),
          ('F1-macro ≥ %.2f' % TARGETS['f1_macro'], R['table'][BEST]['f1_macro'], R['table'][BEST]['f1_macro'] >= TARGETS['f1_macro']),
          ('Recall de Descarte ≥ %.2f' % TARGETS['recall_descarte'], R['best']['recall']['Descarte'], R['best']['recall']['Descarte'] >= TARGETS['recall_descarte']),
          ('Latencia < %.0f ms' % TARGETS['latency_ms'], lat_best, lat_best < TARGETS['latency_ms'])]
crit = pd.DataFrame(checks, columns=['criterio', 'valor medido', 'cumple']); print(crit.round(3).to_string(index=False))
lo_c = R['table'][BEST]['ci_acc']
print(f"\nIC95 de la exactitud: {lo_c}. Un criterio se da por cumplido con holgura solo si el límite inferior también lo supera.")
R['criteria'] = crit.to_dict('records')''')

nb.md(r"""## 12. Comparación con la literatura
Las cifras publicadas no son directamente comparables: cambian las clases, el número de
imágenes y, sobre todo, el protocolo de partición. Esta tabla es solo orientativa.

| Trabajo | Datos | Tarea | Resultado reportado | Partición agrupada por casi-duplicados |
|---|---|---|---|---|
| Meshram y Patil (2022), FruitNet | 19 526 imágenes, 6 frutas, 3 calidades | Presentación del dataset (Data in Brief) | Sin modelos de referencia | — |
| Morshed et al. (2022), arXiv:2212.04255 | 19 526 imágenes, 18 clases (fruta × calidad) | DenseNet | 99,67 % de exactitud | No descrita en el resumen |
| Este trabajo | Ver §1 | 3 clases de calidad (+ tamaño medido) | Ver §2 | Sí |

Con ráfagas de fotos casi idénticas repartidas entre entrenamiento y prueba, las cifras
tienden a ser más altas; por eso una exactitud menor con partición agrupada no implica un
modelo peor.""")

nb.md("## 13. Exportación de cifras y figuras para el informe")
nb.code(r'''names = ['Clase mayoritaria', 'Random Forest', 'XGBoost', 'CNN']
vals = [R['table'][n]['f1_macro'] for n in names]
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
ax[0].bar(range(len(names)), vals, color=['#888', '#4c72b0', '#dd8452', '#55a868']); ax[0].set_xticks(range(len(names)))
ax[0].set_xticklabels(['Base', 'RF', 'XGB', 'CNN']); ax[0].set_ylim(0, 1); ax[0].set_ylabel('F1-macro (test)')
for i, v in enumerate(vals): ax[0].text(i, v + 0.01, f"{v:.3f}", ha='center', fontsize=8)
w = 0.38
for j, (src, col) in enumerate([(s_, c_) for s_, c_ in (('kaggle', '#4c72b0'), ('propio', '#dd8452')) if s_ in by_src.index]):
    r = by_src.loc[src]; ax[1].bar(np.arange(3) + (j - .5) * w, [r['F1 Random Forest'], r['F1 XGBoost'], r['F1 CNN']], w, label=src, color=col)
ax[1].set_xticks(range(3)); ax[1].set_xticklabels(['RF', 'XGB', 'CNN']); ax[1].set_ylim(0, 1); ax[1].set_ylabel('F1-macro por fuente'); ax[1].legend()
plt.tight_layout(); plt.savefig(FIGURES_DIR / "fig_modelos.pdf", bbox_inches="tight"); plt.show()
import shutil; shutil.copy(FIGURES_DIR / "fase4_cnn_curvas.pdf", FIGURES_DIR / "fig_cnn_curvas.pdf")
json.dump(R, open(FIGURES_DIR / "report_numbers.json", "w"), indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
print("Cifras exportadas a reports/figures/report_numbers.json")''')

nb.md(r"""## 14. Conclusiones de la evaluación
Complete esta celda después de ejecutar con los datos reales: *(i)* qué modelo se elige y
con qué evidencia; *(ii)* si la diferencia entre modelos es significativa (§3); *(iii)* el
riesgo residual de Descarte aceptado como Premium con y sin abstención (§4, §5); *(iv)* el
resultado del experimento entre fuentes y del AUC de fuente (§7); *(v)* las causas de error
vistas en las galerías (§8); *(vi)* los criterios no cumplidos (§11). El informe debe
reproducir estas cifras tal como salen de `report_numbers.json`.""")

nb.write(OUT, timeout=43200)
