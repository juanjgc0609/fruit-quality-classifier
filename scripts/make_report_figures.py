"""
Genera las figuras VECTORIALES (PDF) del informe a partir de las salidas guardadas
en los notebooks ejecutados. No re-entrena nada: toda cifra se lee del texto de
salida de los notebooks (así informe, figuras y notebooks no pueden divergir).

Uso:  python scripts/make_report_figures.py
Salida: reports/figures/fig_*.pdf  y  reports/figures/report_numbers.json
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"
OUT = ROOT / "reports" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False})
CLASSES = ["Premium", "Estándar", "Descarte"]


def outputs(path: Path) -> list[str]:
    nb = json.loads(path.read_text(encoding="utf8"))
    res = []
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        txt = ""
        for o in c.get("outputs", []):
            if o.get("output_type") == "stream":
                txt += "".join(o.get("text", []))
            elif "data" in o and "text/plain" in o["data"]:
                txt += "".join(o["data"]["text/plain"])
        res.append(txt)
    return res


ev = "\n".join(outputs(NB / "5_evaluation/model_evaluation.ipynb"))
cnn = outputs(NB / "4_modeling/cnn.ipynb")

# --- Tabla comparativa (accuracy, F1-macro) -------------------------------------
table = {}
for name in ["Baseline", "Random Forest", "XGBoost", "CNN"]:
    m = re.search(rf"^\s*{name}\s+([0-9.]+)\s+([0-9.]+)\s*$", ev, re.M)
    table[name] = {"accuracy": float(m.group(1)), "f1_macro": float(m.group(2))}

# --- Desglose por fuente ---------------------------------------------------------
by_src = {}
cur = None
for line in ev.splitlines():
    m = re.match(r"^(kaggle|propio)?\s*(Random Forest|XGBoost|CNN)\s+(\d+)\s+([0-9.]+)\s+([0-9.]+)\s*$",
                 line.strip() if False else line)
    if m:
        cur = m.group(1) or cur
        by_src.setdefault(cur, {})[m.group(2)] = {
            "n": int(m.group(3)), "accuracy": float(m.group(4)), "f1_macro": float(m.group(5))}

# --- Matriz de confusión de XGBoost (derivada y verificada) ----------------------
xgb_block = ev[ev.index("=== XGBoost ==="):ev.index("=== CNN ===")]
rows = {c: re.search(rf"{c}\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+(\d+)", xgb_block) for c in CLASSES}
prec = np.array([float(rows[c].group(1)) for c in CLASSES])
rec = np.array([float(rows[c].group(2)) for c in CLASSES])
sup = np.array([int(rows[c].group(4)) for c in CLASSES])
pairs = {}
for a, b, n in re.findall(r"^\s*(Premium|Estándar|Descarte)\s+->\s+(Premium|Estándar|Descarte)\s*:\s*(\d+)", ev, re.M):
    pairs[(a, b)] = int(n)
cm = np.zeros((3, 3), int)
for i, a in enumerate(CLASSES):
    for j, b in enumerate(CLASSES):
        if (a, b) in pairs:
            cm[i, j] = pairs[(a, b)]
for i in range(3):                       # el par omitido (top-5) se obtiene por diferencia
    cm[i, i] = int(round(rec[i] * sup[i]))
    miss = sup[i] - cm[i].sum()
    if miss:
        empty = [j for j in range(3) if j != i and cm[i, j] == 0]
        assert len(empty) == 1, "no se pudo reconstruir la matriz de confusión"
        cm[i, empty[0]] = miss
assert (cm.sum(1) == sup).all()
assert np.allclose(np.diag(cm) / cm.sum(0), prec, atol=6e-4), "precisión no coincide con el notebook"
assert cm.sum() - np.trace(cm) == 102, "errores totales no coinciden con el notebook"

# --- Curvas de aprendizaje de la CNN (variante ganadora: con mixed_seg) ----------
log = next(t for t in cnn if "Epoch 1/40" in t and "con mixed_seg" in t)
ep = re.findall(r"accuracy: ([0-9.]+) - loss: ([0-9.]+) - val_accuracy: ([0-9.]+) - val_loss: ([0-9.]+)", log)
acc, loss, vacc, vloss = (np.array([float(r[k]) for r in ep]) for k in range(4))
best = int(np.argmin(vloss))

# --- Ablation --------------------------------------------------------------------
abl = {}
for m in re.finditer(r"(Random Forest|XGBoost)\s+(con|sin) mixed_seg\s+([0-9.]+)\s+([0-9.]+)", ev):
    abl.setdefault(m.group(1), {})[f"{m.group(2)} mixed_seg"] = float(m.group(4))
for m in re.finditer(r"^\s*(con|sin) mixed_seg\s+([0-9.]+)\s+([0-9.]+)\s*$", ev, re.M):
    abl.setdefault("CNN", {})[f"{m.group(1)} mixed_seg"] = float(m.group(3))

numbers = {"table": table, "by_source": by_src, "xgb_confusion": cm.tolist(),
           "cnn_epochs": len(acc), "cnn_best_epoch": best + 1,
           "cnn_train_acc_best": float(acc[best]), "cnn_val_acc_best": float(vacc[best]),
           "cnn_train_loss_best": float(loss[best]), "cnn_val_loss_best": float(vloss[best]),
           "ablation_f1_test": abl}
(OUT / "report_numbers.json").write_text(json.dumps(numbers, indent=2, ensure_ascii=False), encoding="utf8")

# ============================ Figuras ============================================
C = {"b": "#4C72B0", "o": "#DD8452", "g": "#55A868", "k": "#7f7f7f"}

# Fig. A: comparación de modelos (global y por fuente)
fig, ax = plt.subplots(1, 2, figsize=(3.45, 2.0), gridspec_kw={"width_ratios": [1.1, 1]})
names = ["Baseline", "Random Forest", "XGBoost", "CNN"]
x = np.arange(len(names))
ax[0].bar(x, [table[n]["f1_macro"] for n in names], color=[C["k"], C["b"], C["o"], C["g"]], width=0.7)
for i, n in enumerate(names):
    ax[0].text(i, table[n]["f1_macro"] + 0.012, f'{table[n]["f1_macro"]:.3f}', ha="center", fontsize=6)
ax[0].set_xticks(x, ["Base", "RF", "XGB", "CNN"]); ax[0].set_ylim(0, 1.08); ax[0].set_ylabel("F1-macro (test)")
w = 0.36
mods = ["Random Forest", "XGBoost", "CNN"]
for k, (src, col) in enumerate([("kaggle", C["b"]), ("propio", C["o"])]):
    v = [by_src[src][m]["f1_macro"] for m in mods]
    ax[1].bar(np.arange(3) + (k - 0.5) * w, v, w, color=col, label=src.capitalize())
ax[1].set_xticks(range(3), ["RF", "XGB", "CNN"]); ax[1].set_ylim(0.5, 1.0); ax[1].legend(fontsize=6, frameon=False, loc="upper left")
ax[1].set_ylabel("F1-macro por fuente")
fig.tight_layout(pad=0.4); fig.savefig(OUT / "fig_modelos.pdf"); plt.close(fig)

# Fig. B: matriz de confusión XGBoost
fig, a = plt.subplots(figsize=(2.4, 2.1))
a.imshow(cm, cmap="Blues")
for i in range(3):
    for j in range(3):
        a.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
a.set_xticks(range(3), CLASSES, rotation=25); a.set_yticks(range(3), CLASSES)
a.set_xlabel("Predicha"); a.set_ylabel("Real")
fig.tight_layout(pad=0.4); fig.savefig(OUT / "fig_cm_xgboost.pdf"); plt.close(fig)

# Fig. C: curvas de aprendizaje CNN
fig, ax = plt.subplots(1, 2, figsize=(3.45, 1.7))
e = np.arange(1, len(acc) + 1)
ax[0].plot(e, loss, label="train", color=C["b"]); ax[0].plot(e, vloss, label="val", color=C["o"])
ax[0].axvline(best + 1, ls=":", color=C["k"]); ax[0].set_title("Pérdida"); ax[0].set_xlabel("época"); ax[0].legend(fontsize=6, frameon=False)
ax[1].plot(e, acc, color=C["b"]); ax[1].plot(e, vacc, color=C["o"])
ax[1].axvline(best + 1, ls=":", color=C["k"]); ax[1].set_title("Accuracy"); ax[1].set_xlabel("época")
fig.tight_layout(pad=0.4); fig.savefig(OUT / "fig_cnn_curvas.pdf"); plt.close(fig)

print(json.dumps(numbers, indent=1, ensure_ascii=False)[:1800])
