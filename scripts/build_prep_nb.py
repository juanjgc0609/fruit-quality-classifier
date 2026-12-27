"""Genera notebooks/3_data_preparation/preprocessing.ipynb (FRUIT_EXECUTE=1 para ejecutarlo)."""
from _nbtools import BOOT, NB, ROOT

OUT = ROOT / "notebooks/3_data_preparation/preprocessing.ipynb"
nb = NB()

nb.md(r"""# Fase 3 — Preparación de los datos
**Proyecto:** FruitVision — Clasificación de calidad y tamaño de frutas

---
Produce un conjunto limpio, **sin fuga**, con las dos fuentes bajo control, y
documenta cada decisión con evidencia. Cambios frente a la versión original del
proyecto, y por qué:

| Problema detectado | Qué se hace aquí |
|---|---|
| Fuente y clase confundidas (casi todo Estándar viene de una fuente) | Tope por *fruta × calidad × fuente*, diagnóstico χ²/V de Cramér y evaluación por fuente |
| Segmentación devolvía la imagen completa con fondo claro | Corrección de polaridad de Otsu; se mide la tasa de *fallback* antes y después |
| Tamaño sin verificación | Robustez del diámetro a resolución y compresión |
| Heurística de daño sin validar | Muestra para anotación humana y acuerdo kappa |
| Fotos propias sin auditoría de privacidad | Conteo de metadatos GPS y limpieza |

**Requisitos:** `data/external/` (dataset de Kaggle) y `data/raw/` (fotos propias) con
la estructura `<Calidad> Quality_Fruits/<Fruta>_<Calidad>/*.jpg`.""")

nb.code(BOOT + r'''
import json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from scipy.stats import chi2_contingency
sns.set_theme(style="whitegrid")

from src.config import (QUALITY_CLASSES, SIZE_CLASSES, CAP_PER_FRUIT_QUALITY,
                        CAP_PER_FRUIT_QUALITY_SOURCE, FIGURES_DIR, PROCESSED_DIR,
                        EXTERNAL_DIR, RAW_DIR, ANNOTATIONS_DIR, SEED)
from src.data import preprocessing as prep
from src.data.segmentation import segment_fruit
from src.data.paths import load_image_rgb
from src.data import privacy
SUMMARY = {}
print("Repo:", ROOT)''')

nb.md("## 0. Comprobación de los datos de entrada")
nb.code(r'''for name, d in [("Kaggle (data/external)", EXTERNAL_DIR), ("Propio (data/raw)", RAW_DIR)]:
    n = sum(1 for _ in d.rglob("*.jpg")) + sum(1 for _ in d.rglob("*.png")) + sum(1 for _ in d.rglob("*.jpeg")) if d.exists() else 0
    print(f"{name:24s}: {n} imágenes")
    assert n > 0, f"No hay imágenes en {d}. Descargue/copie los datos (ver data/README.md)."''')

nb.md("## 1. Carga combinada y composición por fuente")
nb.code(r'''raw = prep.load_combined_labels()
print("\n[calidad × fuente]")
print(pd.crosstab(raw['quality'], raw['source']).reindex(QUALITY_CLASSES))
print("\n[fruta × calidad × fuente]")
print(pd.crosstab([raw['fruit'], raw['quality']], raw['source']))''')

nb.md(r"""### 1.1 Auditoría de privacidad de las fotos propias
Las fotos tomadas con teléfono pueden traer coordenadas GPS en los metadatos EXIF.
Se cuentan y se genera una copia limpia (solo píxeles) **sin modificar los originales**.""")
nb.code(r'''own_paths = raw.loc[raw['source'] == 'propio', 'abs_path'].tolist()
with_gps = [p for p in own_paths if privacy.has_gps(p)]
print(f"Fotos propias: {len(own_paths)} | con GPS: {len(with_gps)}")
SUMMARY['privacy'] = {'fotos_propias': len(own_paths), 'con_gps': len(with_gps)}
if with_gps:
    clean_dir = RAW_DIR.parent / "raw_clean"
    n = privacy.sanitize_folder(RAW_DIR, clean_dir)
    left = sum(1 for p in clean_dir.rglob('*') if p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.webp') and privacy.has_gps(p))
    print(f"Copia limpia en {clean_dir}: {n} archivos | con GPS tras limpiar: {left}")
    assert left == 0
    SUMMARY['privacy']['con_gps_tras_limpiar'] = left
else:
    print("No se encontró GPS en las fotos propias.")''')

nb.md(r"""### 1.2 Auditoría de archivos
Se excluyen, y se listan en `data/processed/excluded.csv`: ilegibles, muy pequeñas,
casi negras o quemadas, sin color (copias en gris), con marca de imagen generada por IA
en sus metadatos, copias exactas (SHA-256) y copias exactas con etiquetas
contradictorias (se eliminan todas, porque no se sabe cuál es la correcta).""")
nb.code(r'''from src.data.audit import audit
usable, dropped = audit(raw)
print(f"Utilizables: {len(usable)} | excluidas: {len(dropped)}")
if len(dropped):
    print(pd.crosstab(dropped['motivo'], dropped['source']))
SUMMARY['audit'] = {'usable': int(len(usable)), 'excluded': {k: int(v) for k, v in dropped['motivo'].value_counts().items()}}
raw = usable''')

nb.md(r"""### 1.3 Procedencia, forma de adquisición e identidad
Tres comprobaciones sobre los nombres de archivo, antes de submuestrear:
1. **Procedencia**: los nombres del conjunto público *Fruits fresh and rotten* que aparecen
   en `data/raw` pasan a la fuente `terceros`. No son fotos del equipo y deben citarse.
2. **Adquisición frente a calidad**: si cada clase se obtuvo de una forma distinta
   (capturas de pantalla, fotos numeradas, ráfagas), el modelo puede acertar reconociendo
   la forma y no la fruta. Ninguna técnica de entrenamiento lo corrige; se corrige con datos.
3. **Identidad**: los grupos se calculan sobre todas las imágenes, para que el tope no
   rompa las ráfagas.""")
nb.code(r'''from src.data.identity import capture_family
raw = prep.relabel_third_party(raw)
raw['family'] = raw['abs_path'].map(capture_family)
print(pd.crosstab(raw['source'], raw['quality']).reindex(columns=QUALITY_CLASSES))
own = raw[raw['source'] == 'propio']
if len(own):
    fam = pd.crosstab(own['family'], own['quality']).reindex(columns=QUALITY_CLASSES, fill_value=0)
    print("\n[propio] forma de adquisición × calidad\n", fam)
    V_fam = float(np.sqrt(chi2_contingency(fam)[0] / (fam.values.sum() * max(min(fam.shape) - 1, 1)))) if min(fam.shape) > 1 else float('nan')
    print(f"V de Cramér = {V_fam:.3f}")
    SUMMARY['family_quality'] = {'table': fam.to_dict(), 'cramers_v': V_fam}
    if V_fam > 0.3:
        print("ADVERTENCIA GRAVE: en las fotos propias la forma de adquisición predice la calidad. "
              "Las métricas sobre esta fuente no demuestran que el modelo evalúe la fruta.")
SUMMARY['third_party'] = int((raw['source'] == 'terceros').sum())
from src.data.audit import capture_time
from src.data.identity import is_augmented
from src.config import MAX_PER_GROUP, PURGE_SECONDS
raw['captured_at'] = pd.to_numeric(raw['abs_path'].map(capture_time), errors='coerce')
raw['group_id'] = prep.group_images(raw)
raw = prep.use_clean_images(raw)
per_cell = raw.groupby(['source', 'quality', 'fruit']).agg(fotos=('path', 'size'), frutas_distintas=('group_id', 'nunique'))
print("\nFotos frente a grupos (fruta o ráfaga):"); print(per_cell.to_string())
print(f"Copias aumentadas: {int(raw['abs_path'].map(is_augmented).sum())}")
SUMMARY['photos_vs_groups'] = per_cell.reset_index().to_dict('records')
before = len(raw); raw = prep.limit_per_group(raw)
print(f"Con un máximo de {MAX_PER_GROUP} fotos por grupo: {before} -> {len(raw)}")
photo = lambda r: r['original'] if 'original' in r else r['abs_path']''')

nb.md(r"""## 2. Balanceo por tope
Dos topes: (a) por **fruta × calidad × fuente** para que ninguna fuente aporte casi
toda una clase, y (b) por **fruta × calidad** para que ninguna fruta domine
(Pomegranate_Good inflaba Premium, EDA §2.3). El residual lo absorbe `class_weight='balanced'`.""")
nb.code(r'''capped_orig = prep.apply_cap(raw, CAP_PER_FRUIT_QUALITY, None)
capped = prep.apply_cap(raw, CAP_PER_FRUIT_QUALITY, CAP_PER_FRUIT_QUALITY_SOURCE)

def source_share(d):
    t = pd.crosstab(d['quality'], d['source'], normalize='index').reindex(QUALITY_CLASSES)
    return (100 * t).round(1)

print(f"Solo tope por fruta×calidad (n={len(capped_orig)}) — % de cada clase por fuente:")
print(source_share(capped_orig))
print(f"\nCon tope por fuente={CAP_PER_FRUIT_QUALITY_SOURCE} (n={len(capped)}) — % de cada clase por fuente:")
print(source_share(capped))

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for a, d, t in [(ax[0], capped_orig, "Solo tope fruta×calidad"), (ax[1], capped, "Con tope por fuente")]:
    pd.crosstab(d['quality'], d['source']).reindex(QUALITY_CLASSES).plot.bar(stacked=True, ax=a, rot=0)
    a.set_title(t); a.set_xlabel("Calidad"); a.set_ylabel("Imágenes")
plt.tight_layout(); plt.savefig(FIGURES_DIR / "fase3_balanceo.pdf", bbox_inches="tight"); plt.show()

print("\nComposición de Premium por fruta (antes → después):")
print(pd.concat([raw[raw.quality=='Premium']['fruit'].value_counts(normalize=True).round(3).rename('antes'),
                 capped[capped.quality=='Premium']['fruit'].value_counts(normalize=True).round(3).rename('después')], axis=1))''')

nb.md(r"""### 2.1 Diagnóstico de la confusión fuente–clase
Si la fuente predice la clase, un modelo puede aprender el fondo, la cámara o la luz.
Se mide con χ² y V de Cramér; el valor debe reportarse aunque no pueda eliminarse.""")
nb.code(r'''ct = pd.crosstab(capped['quality'], capped['source'])
chi2, pval, dof, _ = chi2_contingency(ct)
V = float(np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1))))
print(ct.reindex(QUALITY_CLASSES))
print(f"\nχ²({dof}) = {chi2:.1f}, p = {pval:.2e}, V de Cramér = {V:.3f}")
SUMMARY['source_class'] = {'chi2': float(chi2), 'dof': int(dof), 'p': float(pval), 'cramers_v': V,
                           'share_pct': source_share(capped).to_dict()}
if V > 0.3:
    print("ADVERTENCIA: la fuente está fuertemente asociada a la clase. Interprete con cautela cualquier "
          "métrica global y use la evaluación por fuente y el experimento leave-one-source-out (Fase 5).")''')

nb.md(r"""## 3. Anti-fuga: casi-duplicados, copias giradas y ráfagas
El dataset trae varias fotos de la misma fruta. Si una cae en train y otra en test, el
modelo reconoce el ejemplar y la métrica sube sin que haya aprendido calidad. Se agrupan
en una sola unidad las imágenes (a) casi idénticas (dHash, Hamming ≤ 5), (b) iguales tras
rotarlas o voltearlas, (c) tomadas en la misma carpeta con 10 s o menos entre una y la
siguiente, y (d) del mismo video o la misma imagen base según su nombre: los 200 cuadros
`foto_N` de cada carpeta son **una** fruta girando en la mano. Una misma manzana cambia de
pose en 4 s, así que (c) no exige parecido: prefiere unir dos frutas a separar dos poses.

De cada grupo entran como máximo 20 fotos. La partición se hace **por grupo**, estratificada
por fruta y calidad. Después se retiran de validación, prueba y externa las fotos tomadas a
menos de 30 s de otra partición, por si una fruta siguió después de una pausa. Las copias
aumentadas solo entrenan. Una parte de los grupos formados solo por
fotos propias se aparta como **prueba externa**, que ningún modelo ve.

AgriFreshNET fotografía **las mismas frutas día tras día** (bananos del 2 de noviembre al 1 de
diciembre y del 20 al 28 de enero). Agrupar por ráfagas no basta: el mismo banano del lunes y
del martes caería en particiones distintas. Por eso ese conjunto solo entrena, con una fruta
por grupo en la validación cruzada. La excepción son los bananos de enero: hay 50 días de
separación y en ese conjunto un banano dura como máximo 13, así que son otros ejemplares y
van a prueba.""")
nb.code(r'''from src.config import OWN_EXTERNAL_RATIO
capped = capped.copy()
print(f"{len(capped)} imágenes -> {capped['group_id'].nunique()} grupos")
sizes = capped.groupby('group_id').size()
print(f"Tamaño de grupo: mediana {sizes.median():.0f}, máximo {sizes.max()}, "
      f"imágenes en grupos con >1 imagen: {100*(capped['group_id'].map(sizes)>1).mean():.1f}%")
if sizes.max() > 0.05 * len(capped):
    print("ADVERTENCIA: hay un grupo con más del 5 % de las imágenes; revise si el criterio está uniendo frutas distintas.")
print("\n% de imágenes en grupos por fuente:")
print((100 * capped.assign(burst=capped['group_id'].map(sizes) > 1).groupby('source')['burst'].mean()).round(1))
mixed_labels = capped.groupby('group_id')['quality'].nunique()
print(f"Grupos con más de una etiqueta de calidad: {int((mixed_labels > 1).sum())} (revisar a mano)")

split_df = prep.grouped_split(capped, OWN_EXTERNAL_RATIO)
print(pd.crosstab(split_df['quality'], split_df['split']).reindex(QUALITY_CLASSES))
span = split_df.groupby('group_id')['split'].nunique()
assert (span > 1).sum() == 0
split_df = prep.purge_neighbors(prep.drop_augmented_outside_train(split_df))
print("\nFrutas distintas por partición:")
print(pd.crosstab([split_df['quality'], split_df['fruit']], split_df['split'], values=split_df['group_id'], aggfunc='nunique').fillna(0).astype(int).to_string())
few = split_df[split_df['split'].isin(['val', 'test'])].groupby(['split', 'quality'])['group_id'].nunique()
if (few < 30).any():
    print("ADVERTENCIA: hay clases con menos de 30 frutas distintas en validación o prueba; sus intervalos serán anchos:", few[few < 30].to_dict())
print("\nGrupos que cruzan más de una partición: 0")''')

nb.md(r"""### 3.0 Sensibilidad de los grupos y revisión visual
Un criterio demasiado laxo une frutas distintas y deja particiones deformadas; uno
demasiado estricto reparte ráfagas entre train y test. **Antes de seguir, mire la galería:**
cada fila debe mostrar la misma fruta o la misma sesión de fotos.""")
nb.code(r'''from src.data import dedup
paths = [photo(r) for _, r in capped.iterrows()]
paths = [str(prep.resolve_path(p)) for p in paths]
rows = []
for d in (10, 20, 30):
    g = dedup.assign_groups(paths, pixel_diff=d)
    c = pd.Series(g).value_counts()
    rows.append({'PIXEL_DIFF': d, 'grupos': len(c), 'grupo mayor': int(c.iloc[0]),
                 '% imágenes agrupadas': round(100 * float(c[c > 1].sum()) / len(g), 1)})
print(pd.DataFrame(rows).to_string(index=False))
SUMMARY['group_sensitivity'] = rows

largest = sizes[sizes > 1].sort_values(ascending=False).head(5).index
if len(largest):
    fig, axes = plt.subplots(len(largest), 6, figsize=(12, 2.1 * len(largest)), squeeze=False)
    for row, gid in zip(axes, largest):
        members = capped[capped['group_id'] == gid]
        picks = members.sample(min(6, len(members)), random_state=SEED)
        for ax in row: ax.axis('off')
        for ax, (_, r) in zip(row, picks.iterrows()):
            ax.imshow(load_image_rgb(photo(r))); ax.set_title(f"grupo {gid} (n={len(members)})", fontsize=8)
    plt.tight_layout(); plt.savefig(FIGURES_DIR / "fase3_grupos.pdf", bbox_inches="tight"); plt.show()''')

nb.md(r"""### 3.1 ¿Cuántas fotos de prueba habrían tenido una gemela en entrenamiento?
Se compara con una partición aleatoria por imagen, la que usaría un proyecto sin agrupar.""")
nb.code(r'''rand = prep.stratified_split(capped)
tr_groups = set(rand.loc[rand['split'] == 'train', 'group_id'])
leak = float(rand.loc[rand['split'] == 'test', 'group_id'].isin(tr_groups).mean())
print(f"Partición aleatoria: {100*leak:.1f}% del test con una imagen de su mismo grupo en train. Partición agrupada: 0 %.")
SUMMARY['leakage'] = {'random_split_test_with_twin_pct': 100 * leak, 'grouped_pct': 0.0,
                      'groups': int(capped['group_id'].nunique()), 'max_group': int(sizes.max())}''')

nb.md(r"""## 4. Segmentación y tamaño
### 4.1 Corrección de polaridad de Otsu
Con fondo claro uniforme, la segmentación original tomaba el fondo como fruta y
devolvía la imagen completa (`fallback=True`, diámetro normalizado 0,707). Se mide
la tasa de ese fallo con y sin corrección sobre una muestra.""")
nb.code(r'''sample = capped.sample(min(400, len(capped)), random_state=SEED)
rows = []
for _, r in sample.iterrows():
    img = load_image_rgb(photo(r))
    if img is None: continue
    a = segment_fruit(img, fix_polarity=False); b = segment_fruit(img, fix_polarity=True)
    rows.append({'source': r['source'], 'fallback_orig': a.fallback, 'fallback_fix': b.fallback,
                 'd_orig': a.diameter_norm, 'd_fix': b.diameter_norm})
seg_cmp = pd.DataFrame(rows)
print((100 * seg_cmp.groupby('source')[['fallback_orig', 'fallback_fix']].mean()).round(1).rename(
    columns={'fallback_orig': '% fallback (original)', 'fallback_fix': '% fallback (corregido)'}))
print(f"\nMediana del diámetro normalizado: original {seg_cmp.d_orig.median():.3f} | corregido {seg_cmp.d_fix.median():.3f}")
SUMMARY['segmentation'] = {'n': len(seg_cmp),
    'fallback_pct_orig': float(100 * seg_cmp.fallback_orig.mean()),
    'fallback_pct_fix': float(100 * seg_cmp.fallback_fix.mean())}''')

nb.md("### 4.2 Manifests con tamaño (terciles aprendidos solo en train)")
nb.code(r'''df = prep.build_manifests()
thr = df.attrs['size_thresholds']
print(f"\nUmbrales de tamaño: Pequeño < {thr[0]:.3f} ≤ Mediano < {thr[1]:.3f} ≤ Grande")
print("\n[calidad × partición]")
print(pd.crosstab(df['quality'], df['split']).reindex(QUALITY_CLASSES)[['train','val','test']])
SUMMARY['size_thresholds'] = {'q33': float(thr[0]), 'q66': float(thr[1])}''')

nb.code(r'''fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].hist(df['diameter_norm'].dropna(), bins=40, color="#69c", edgecolor="white")
ax[0].axvline(thr[0], color="red", ls="--", label=f"q33={thr[0]:.3f}")
ax[0].axvline(thr[1], color="darkred", ls="--", label=f"q66={thr[1]:.3f}")
ax[0].set_title("Diámetro normalizado"); ax[0].set_xlabel("diámetro / diagonal"); ax[0].legend()
pd.crosstab(df['size'], df['split']).reindex(SIZE_CLASSES)[['train','val','test']].plot.bar(ax=ax[1], stacked=True, rot=0)
ax[1].set_title("Clase de tamaño por partición"); ax[1].set_xlabel("Tamaño")
plt.tight_layout(); plt.savefig(FIGURES_DIR / "fase3_tamano.pdf", bbox_inches="tight"); plt.show()''')

nb.md(r"""### 4.3 Robustez de la medida de tamaño
El tamaño es el diámetro del círculo de igual área normalizado por la diagonal de la
imagen: mide **cuánto llena la fruta el encuadre**, no su tamaño físico. Se verifica
cuánto cambia al reducir la resolución a la mitad y al comprimir en JPEG (calidad 30).""")
nb.code(r'''import cv2
from src.data.segmentation import assign_size_class
from src.config import SEGMENT_FIX_POLARITY
te_s = df[df['split'] == 'test'].sample(min(150, (df['split'] == 'test').sum()), random_state=SEED)
rel, changed = [], []
for _, r in te_s.iterrows():
    img = load_image_rgb(r['abs_path'])
    if img is None: continue
    d0 = segment_fruit(img, fix_polarity=SEGMENT_FIX_POLARITY).diameter_norm
    half = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode('.jpg', cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 30])
    jpg = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    for variant in (half, jpg):
        d1 = segment_fruit(variant, fix_polarity=SEGMENT_FIX_POLARITY).diameter_norm
        rel.append(abs(d1 - d0) / d0)
        changed.append(assign_size_class(d1, thr) != assign_size_class(d0, thr))
rel = np.array(rel)
print(f"Cambio relativo del diámetro: mediana {100*np.median(rel):.1f}% | p95 {100*np.percentile(rel,95):.1f}%")
print(f"Imágenes que cambian de clase de tamaño: {100*np.mean(changed):.1f}%")
SUMMARY['size_robustness'] = {'median_rel_change_pct': float(100*np.median(rel)),
                              'p95_rel_change_pct': float(100*np.percentile(rel,95)),
                              'class_change_pct': float(100*np.mean(changed))}''')

nb.md("### 4.4 Ejemplos de segmentación")
nb.md(r"""### Segmentación clásica frente a U²-Net (opcional)
Si está instalado `rembg`, se mide el solapamiento (IoU) con la máscara de Otsu. Un IoU
bajo señala fotos donde el fondo confunde a la segmentación clásica y, con ello, el tamaño.""")
nb.code(r'''try:
    from rembg import remove
except ImportError:
    remove = None
    print("PENDIENTE (opcional): pip install rembg para comparar con U²-Net.")
if remove is not None:
    ious = []
    for p in df[df['source'] != 'mixed_seg']['abs_path'].sample(min(60, len(df)), random_state=SEED):
        im = load_image_rgb(p)
        a = segment_fruit(im, fix_polarity=SEGMENT_FIX_POLARITY).mask > 0
        b = remove(im, only_mask=True) > 127
        ious.append((a & b).sum() / max((a | b).sum(), 1))
    print(f"IoU Otsu vs U²-Net: mediana {np.median(ious):.3f} | fracción con IoU<0,7: {np.mean(np.array(ious) < 0.7):.3f}")
    SUMMARY['rembg_iou_median'] = float(np.median(ious))''')

nb.code(r'''samples = df[df['source'] != 'mixed_seg'].sample(3, random_state=7)
fig, axes = plt.subplots(3, 2, figsize=(8, 11))
for i, (_, row) in enumerate(samples.iterrows()):
    img = load_image_rgb(row['abs_path']); seg = segment_fruit(img, fix_polarity=SEGMENT_FIX_POLARITY)
    x, y, w, h = seg.bbox; vis = img.copy()
    cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 0, 0), max(2, img.shape[1] // 150))
    axes[i, 0].imshow(vis); axes[i, 0].set_title(f"{row['fruit']} | {row['quality']} | {row['size']} | {row['source']}", fontsize=9)
    axes[i, 1].imshow(seg.mask, cmap='gray'); axes[i, 1].set_title(f"máscara · d={seg.diameter_norm:.3f}", fontsize=9)
    for a in axes[i]: a.axis('off')
plt.tight_layout(); plt.savefig(FIGURES_DIR / "fase3_segmentacion_ejemplos.pdf", bbox_inches="tight"); plt.show()''')

nb.md(r"""## 5. Recortes de la carpeta Mixed (solo entrenamiento)
La carpeta Mixed tiene varias frutas por foto. Se segmentan en recortes individuales
y se reetiquetan con una **heurística de daño por color** que no está validada contra
ninguna norma ni contra anotación humana. Por eso:
1. solo entran a **train** (nunca a val/test);
2. si ayudan o no se decide en la Fase 4 con **validación**, no con el test;
3. se exporta una muestra para anotación humana y se mide el acuerdo (sección 6).""")
nb.code(r'''tr = df[df['split'] == 'train']
print("Composición de TRAIN por fuente:")
print(pd.crosstab(tr['quality'], tr['source']).reindex(QUALITY_CLASSES))
seg_rows = df[df['source'] == 'mixed_seg']
if len(seg_rows):
    s = seg_rows.sample(min(6, len(seg_rows)), random_state=1)
    fig, axes = plt.subplots(1, len(s), figsize=(3 * len(s), 3))
    axes = np.atleast_1d(axes)
    for ax, (_, r) in zip(axes, s.iterrows()):
        ax.imshow(load_image_rgb(r['abs_path'])); ax.axis('off'); ax.set_title(f"{r['fruit']}\n{r['quality']}", fontsize=9)
    plt.tight_layout(); plt.savefig(FIGURES_DIR / "fase3_mixed_segmentado.pdf", bbox_inches="tight"); plt.show()
SUMMARY['mixed_crops'] = tr[tr['source'] == 'mixed_seg']['quality'].value_counts().to_dict()''')

nb.md(r"""## 6. Validez de la heurística de daño
Se aplica a imágenes cuya etiqueta viene de la carpeta (Good → Premium, Bad → Descarte).
Si la heurística fuera fiable, debería coincidir con la carpeta; su desacuerdo estima
cuánto ruido mete en las etiquetas de Mixed.""")
nb.code(r'''from src.data.segmentation import segment_instances, assign_quality_by_damage
def audit(sample_df):
    recs = []
    for _, r in sample_df.iterrows():
        im = load_image_rgb(r['abs_path'])
        if im is None: continue
        for inst in segment_instances(im, allow_multiple=False, fruit_name=r['fruit']) or []:
            recs.append({'origen': r['quality'], 'pred': assign_quality_by_damage(inst['damage_pct'])})
    return pd.DataFrame(recs)

cat = prep.load_combined_labels()
A = pd.concat([audit(cat[cat.quality == q].sample(min(300, (cat.quality == q).sum()), random_state=1))
               for q in ['Premium', 'Estándar', 'Descarte']], ignore_index=True)
conf = pd.crosstab(A['origen'], A['pred'], normalize='index').reindex(index=QUALITY_CLASSES, columns=QUALITY_CLASSES).fillna(0).mul(100).round(1)
print("Etiqueta de carpeta (filas) vs etiqueta por heurística (columnas), %:")
print(conf)
agree = float(np.mean(A['origen'] == A['pred']))
print(f"\nAcuerdo global heurística–carpeta: {100*agree:.1f}% (n={len(A)})")
SUMMARY['damage_heuristic'] = {'n': len(A), 'agreement_pct': 100 * agree, 'matrix_pct': conf.to_dict()}''')

nb.md(r"""### 6.1 Muestra para anotación humana
Se exporta una muestra estratificada a `data/annotations/validacion_humana.csv`. Dos
personas del equipo etiquetan **sin ver la etiqueta de carpeta ni la de la heurística**
(columnas `humano_1`, `humano_2`); la celda siguiente calcula el acuerdo (kappa de
Cohen) entre ambas y con la carpeta. Mientras las columnas estén vacías, el
resultado queda como *pendiente*.""")
nb.code(r'''from sklearn.metrics import cohen_kappa_score
path_h = ANNOTATIONS_DIR / "validacion_humana.csv"
if not path_h.exists():
    smp = pd.concat([g.sample(min(len(g), 20), random_state=SEED)
                     for _, g in cat.groupby(['quality', 'source'])])
    out = smp[['path', 'quality', 'source']].rename(columns={'quality': 'carpeta'}).sample(frac=1, random_state=SEED)
    out['humano_1'] = ''; out['humano_2'] = ''
    out.to_csv(path_h, index=False)
    print(f"Plantilla creada: {path_h} ({len(out)} imágenes). Etiquete humano_1 y humano_2 con "
          f"{QUALITY_CLASSES} y vuelva a ejecutar esta celda.")
h = pd.read_csv(path_h).fillna('')
done = h[(h.humano_1.isin(QUALITY_CLASSES)) & (h.humano_2.isin(QUALITY_CLASSES))]
if len(done) >= 30:
    k12 = cohen_kappa_score(done.humano_1, done.humano_2)
    kfold = cohen_kappa_score(done.humano_1, done.carpeta)
    print(f"n={len(done)} | kappa entre anotadores = {k12:.3f} | kappa anotador 1 vs carpeta = {kfold:.3f}")
    SUMMARY['human_validation'] = {'n': len(done), 'kappa_inter': float(k12), 'kappa_vs_folder': float(kfold)}
else:
    print(f"PENDIENTE: {len(done)} imágenes etiquetadas por ambos (mínimo 30).")
    SUMMARY['human_validation'] = {'n': int(len(done)), 'estado': 'pendiente'}''')

nb.md(r"""### 6.2 Terciles de tamaño por fruta
Un banano y una lima no comparten escala: además de los terciles globales se aprenden
terciles por fruta, que la aplicación usa cuando conoce la fruta.""")
nb.code(r'''by_fruit = json.loads((PROCESSED_DIR / "size_thresholds_by_fruit.json").read_text())
print(pd.DataFrame(by_fruit, index=['q33', 'q66']).T.round(3))
SUMMARY['size_thresholds_by_fruit'] = by_fruit''')

nb.md("## 7. Validaciones de integridad")
nb.code(r'''tr = df[df['split']=='train']; va = df[df['split']=='val']; te = df[df['split']=='test']
span = df.groupby('group_id')['split'].nunique()
assert (span > 1).sum() == 0, "FUGA: hay grupos en más de una partición"
assert (va['source']=='mixed_seg').sum()==0 and (te['source']=='mixed_seg').sum()==0
for col in ['quality','quality_idx','fruit','source','size','split']:
    assert df[col].notna().all(), f"NaN en {col}"
for nm, d_ in [('train',tr),('val',va),('test',te)]:
    assert set(d_['quality'].unique()) >= set(QUALITY_CLASSES), f"Falta una clase en {nm}"
miss = sum(1 for p in df['abs_path'].sample(min(200,len(df)), random_state=0) if not pathlib.Path(p).exists())
assert miss == 0
print("Integridad verificada: sin fuga por grupos, mixed_seg solo en train, sin nulos, tres clases por partición.")
print("\nFuente por partición:")
for nm, d_ in [('train',tr),('val',va),('test',te)]:
    print(f"  {nm:5s}: {d_['source'].value_counts().to_dict()}")
print("\nCalidad × fuente en TEST (celdas pequeñas limitan las conclusiones por fuente):")
print(pd.crosstab(te['quality'], te['source']).reindex(QUALITY_CLASSES))
SUMMARY['splits'] = {k: int(v) for k, v in df['split'].value_counts().items()}
SUMMARY['groups'] = int(df['group_id'].nunique())
(FIGURES_DIR / "prep_summary.json").write_text(json.dumps(SUMMARY, indent=1, ensure_ascii=False, default=str))
print("\nResumen guardado en reports/figures/prep_summary.json")''')

nb.md(r"""## 8. Resumen y decisiones

| Componente | Decisión |
|---|---|
| Fuentes | Kaggle (`data/external`) y propia (`data/raw`), por carpetas |
| Clase Estándar | Carpetas Regular de ambas fuentes; Mixed no es una clase |
| Balanceo | Tope por fruta×calidad×fuente y por fruta×calidad, más `class_weight='balanced'` |
| Partición | Agrupada por casi-duplicados (dHash), 70/15/15, estratificada |
| Segmentación | Otsu con corrección de polaridad; tasa de *fallback* reportada |
| Tamaño | Diámetro equivalente normalizado, terciles aprendidos en train; robustez medida |
| Mixed | Segmentado, solo train; su utilidad se decide por validación (Fase 4) |
| Privacidad | GPS auditado y copia limpia de las fotos propias |

**Limitaciones que persisten:** la confusión fuente–clase solo se mitiga, no se elimina;
la heurística de daño necesita la anotación humana de la sección 6.1; el tamaño es
relativo al encuadre.

**Siguiente:** Fase 4 — Modelado.""")

nb.write(OUT, timeout=21600)
