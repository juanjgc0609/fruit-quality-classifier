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
from src.data.paths import load_image_rgb
from src.features.extract import build_feature_matrix
from src.models import calibration as cal
from src.models import metrics as M
R = {}                        # cifras que irán al informe
NB = 200 if SMOKE else 2000   # remuestreos bootstrap
K = len(QUALITY_CLASSES)''')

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
pair_tab = pd.DataFrame(rows).set_index('A vs B'); print(pair_tab.round(4).to_string())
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

nb.md(r"""## 5. Calibración y abstención
Se evalúa en **test** con la temperatura y el umbral ajustados en **validación**. El
sistema se abstiene ("No seguro") cuando la confianza calibrada es menor que el umbral.""")
nb.code(r'''cfg = json.load(open(MODELS_DIR / "inference_config.json"))
def temp(p, T):
    z = np.log(np.clip(p, 1e-9, 1)) / T; z -= z.max(1, keepdims=True); q = np.exp(z); return q / q.sum(1, keepdims=True)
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

nb.md(r"""## 6. Sobreajuste
Se compara entrenamiento, validación y test. El F1 de entrenamiento se obtiene con los
modelos guardados sobre las características/imágenes de train (los recortes de Mixed
se incluyen si el modelo los usó).""")
nb.code(r'''Xtr_f, ytr_f = build_feature_matrix(load_manifest('train'), 'train')
Xva_f, yva_f = build_feature_matrix(load_manifest('val'), 'val')
rows = []
for name, f in [('Random Forest', 'random_forest.pkl'), ('XGBoost', 'xgboost.pkl')]:
    mdl = joblib.load(MODELS_DIR / f)
    rows.append({'modelo': name, 'F1 train': f1m(ytr_f, mdl.predict(Xtr_f)), 'F1 val': f1m(yva_f, mdl.predict(Xva_f)),
                 'F1 test': f1m(y, pred[name])})
hist = json.load(open(MODELS_DIR / "cnn_history.json")); be = int(np.argmin(hist['val_loss']))
tcnn = json.load(open(MODELS_DIR / "cnn_timing.json"))
rows.append({'modelo': 'CNN', 'F1 train': float('nan'), 'F1 val': val_f1['CNN'], 'F1 test': f1m(y, pred['CNN'])})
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
for src in ['kaggle', 'propio']:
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
for src in ['kaggle', 'propio']:
    m = (te['source'] == src).values
    rows.append({'fuente': src, 'n': int(m.sum()), **{f'F1 {k}': f1m(y[m], pred[k][m]) for k in P}, **{f'acc {k}': acc(y[m], pred[k][m]) for k in P}})
by_src = pd.DataFrame(rows).set_index('fuente'); print("\n", by_src.round(3).to_string())
R['by_source'] = by_src.reset_index().to_dict('records'); R['by_source_class'] = by_sc.to_dict('records')''')

nb.md(r"""### 7.2 Experimento *leave-one-source-out*
Se entrena con **una** fuente y se evalúa en la otra (val+test de la fuente que no se
vio). Si el desempeño cae, el modelo aprendió rasgos de la fuente y no solo la calidad.
Incluye la variante con pesos que equilibran la fuente.""")
nb.code(r'''mtr = load_manifest('train'); mva = load_manifest('val'); mte = load_manifest('test')
Xte_f, yte_f, kte = build_feature_matrix(mte, 'test', return_keep=True)
Xtr_f, ytr_f, ktr = build_feature_matrix(mtr, 'train', return_keep=True)
Xva_f, yva_f, kva = build_feature_matrix(mva, 'val', return_keep=True)
mtr, mva, mte = mtr[ktr].reset_index(drop=True), mva[kva].reset_index(drop=True), mte[kte].reset_index(drop=True)
proto = joblib.load(MODELS_DIR / "xgboost.pkl")
par = {k: v for k, v in proto.get_params().items() if v is not None}

def fit_source(src, weighted_by_source=False):
    m = (mtr['source'] == src).values
    w = compute_sample_weight('balanced', ytr_f[m])
    return clone(proto).set_params(**par).fit(Xtr_f[m], ytr_f[m], sample_weight=w)

rows = []
for train_src, test_src in [('kaggle', 'propio'), ('propio', 'kaggle')]:
    mdl = fit_source(train_src)
    for tag, X_, y_, m_ in [('misma fuente (test)', Xte_f, yte_f, mte), ('otra fuente (val+test)',
                            np.vstack([Xva_f, Xte_f]), np.concatenate([yva_f, yte_f]), pd.concat([mva, mte], ignore_index=True))]:
        tgt = train_src if tag.startswith('misma') else test_src
        sel = (m_['source'] == tgt).values
        if sel.sum() == 0: continue
        p_ = mdl.predict(X_[sel]); present = sorted(set(y_[sel]))
        rows.append({'entrena': train_src, 'evalúa en': f"{tgt} — {tag}", 'n': int(sel.sum()), 'clases presentes': len(present),
                     'accuracy': acc(y_[sel], p_), 'F1-macro': f1m(y_[sel], p_),
                     **{f'recall {QUALITY_CLASSES[c]}': float(np.mean(p_[y_[sel] == c] == c)) for c in range(K) if (y_[sel] == c).any()}})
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
    from src.config import CNN_IMG_SIZE
    cnn = tf.keras.models.load_model(MODELS_DIR / "cnn_quality.keras")
    wr = np.where(pred['CNN'] != y)[0][:4]
    fig, axes = plt.subplots(2, max(len(wr), 1), figsize=(3.2 * max(len(wr), 1), 6.4), squeeze=False)
    for j, i in enumerate(wr):
        im = cv2.resize(load_image_rgb(te.loc[i, 'abs_path']), CNN_IMG_SIZE).astype('float32') / 255.0
        cam, k = gradcam(cnn, im)
        axes[0, j].imshow(im); axes[0, j].axis('off'); axes[0, j].set_title(f"real {QUALITY_CLASSES[y[i]]}\npred {QUALITY_CLASSES[k]}", fontsize=9)
        axes[1, j].imshow(im); axes[1, j].imshow(cam, cmap='jet', alpha=.45); axes[1, j].axis('off')
    plt.tight_layout(); plt.savefig(FIGURES_DIR / "fase5_gradcam.pdf", bbox_inches="tight"); plt.show()
except Exception as e:
    print("Grad-CAM no disponible:", repr(e))''')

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

nb.md(r"""## 10. Latencia de extremo a extremo con los modelos reales
Imagen → segmentación → características → modelo → decisión, medida con el mismo código
que usa la aplicación (`src.app.inference.analyze`).""")
nb.code(r'''from src.app.inference import analyze, ML_NAME, CNN_NAME
from src.models.profiling import latency_ms
thr_sz = load_size_thresholds()
ml_best = joblib.load(MODELS_DIR / "best_quality_ml.pkl")
imgs = [load_image_rgb(p) for p in te['abs_path'].head(40 if SMOKE else 100)]; imgs = [i for i in imgs if i is not None]
lat = {'ML': latency_ms(lambda im: analyze(im, ML_NAME, ml_best, None, thr_sz), [(i,) for i in imgs])}
try:
    lat['CNN'] = latency_ms(lambda im: analyze(im, CNN_NAME, ml_best, cnn, thr_sz), [(i,) for i in imgs])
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
for j, (src, col) in enumerate([('kaggle', '#4c72b0'), ('propio', '#dd8452')]):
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

nb.write(OUT, timeout=7200)
