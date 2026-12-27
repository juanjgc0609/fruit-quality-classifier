"""
C2/C3 — Preparación y balanceo de datos
========================================
Construye los manifests (train/val/test) a partir de DOS fuentes combinadas:

  - Kaggle (data/external): Good->Premium, Bad->Descarte.  (Mixed se EXCLUYE)
  - Propio (data/raw):      Good->Premium, Regular->Estándar, Bad->Descarte.

La clase **Estándar** proviene de las imágenes propias "Regular" (1 fruta por
foto), reemplazando a la carpeta Kaggle "Mixed" (varias frutas por foto).

Pasos:
  - Limpieza:  verificación de existencia de archivos.
  - Balanceo (C3):  cap por (fruta × calidad) para evitar que una fruta domine
                    una clase (hallazgo EDA §2.3) + class_weight en los modelos.
  - Split 70/15/15 POR GRUPO (anti-fuga) y estratificado por calidad.
  - Estimación de tamaño (C1) integrada: terciles aprendidos en train.

Salida: data/processed/manifest_{train,val,test}.csv con columnas
        [path, quality, quality_idx, fruit, source, size, diameter_norm,
         group_id, split].
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from src.data.audit import audit, capture_time
from src.data.dedup import assign_groups
from src.data.identity import capture_day, capture_family, identity_key, is_augmented, is_third_party
from src.data.io import HEIF_EXTS, IMAGE_EXTS, imwrite
from src.config import (
    CAP_MIXED_PER_FRUIT_QUALITY,
    CAP_PER_FRUIT_QUALITY,
    CAP_PER_FRUIT_QUALITY_SOURCE,
    CLEAN_REPORT,
    FOLLOW_UP_SOURCES,
    MAX_PER_GROUP,
    PURGE_SECONDS,
    STABLE_SPLIT,
    DAMAGE_PREMIUM_MAX,
    DAMAGE_STANDARD_MAX,
    EXTERNAL_DIR,
    FOLDER_QUALITY_MAP,
    INCLUDE_MIXED_ENRICHMENT,
    LABELS_CSV,
    MIXED_DIRNAME,
    MIXED_MIN_AREA_RATIO,
    OWN_EXTERNAL_RATIO,
    PROCESSED_DIR,
    PROJECT_ROOT,
    PUBLIC_DIR,
    QUALITY_CLASSES,
    QUALITY_TO_IDX,
    RAW_DIR,
    SEED,
    SEGMENT_FIX_POLARITY,
    TEST_RATIO,
    VAL_RATIO,
)
from src.data.public import scan_public
from src.data.paths import load_image_rgb, resolve_path
from src.data.segmentation import (
    assign_quality_by_damage,
    assign_size_class,
    compute_size_thresholds,
    segment_fruit,
    segment_instances,
)


_IMG_EXTS = IMAGE_EXTS


def _scan_folder_dataset(base_dir, source: str) -> pd.DataFrame:
    """Recorre carpetas '<Calidad> Quality_Fruits/<Fruta>_<Calidad>/*.jpg'.

    Mapea la calidad de la carpeta (Good/Regular/Bad) a la clase del proyecto
    según FOLDER_QUALITY_MAP. La fruta se toma del prefijo de la subcarpeta.
    Devuelve columnas [path, quality, fruit, source, abs_path].
    """
    rows = []
    if not base_dir.exists():
        return pd.DataFrame(columns=["path", "quality", "fruit", "source", "abs_path"])
    for quality_dir in sorted(base_dir.glob("* Quality_Fruits")):
        folder_quality = quality_dir.name.split(" ")[0]          # 'Good'/'Bad'/'Regular'
        cls = FOLDER_QUALITY_MAP.get(folder_quality)
        if cls is None:                                          # p. ej. 'Mixed' -> se ignora
            continue
        for fruit_dir in sorted(quality_dir.iterdir()):
            if not fruit_dir.is_dir():
                continue
            fruit = fruit_dir.name.split("_")[0]                 # 'Apple_Good' -> 'Apple'
            for img in fruit_dir.iterdir():
                if img.suffix.lower() in _IMG_EXTS:
                    rows.append({
                        "path": str(img.relative_to(base_dir.parents[1])),
                        "quality": cls, "fruit": fruit, "source": source,
                        "abs_path": img.resolve(),
                    })
    return pd.DataFrame(rows)


def load_combined_labels() -> pd.DataFrame:
    """Combina AMBAS fuentes escaneando carpetas (no depende de labels.csv).

    - Kaggle (`data/external`): Good→Premium, Regular→Estándar, Bad→Descarte.
    - Propio (`data/raw`):       Good→Premium, Regular→Estándar, Bad→Descarte.

    La carpeta Kaggle "Mixed Qualit_Fruits" NO coincide con el patrón
    "* Quality_Fruits", así que queda excluida automáticamente (se trata aparte
    como enriquecimiento). Escanear carpetas (en vez de leer labels.csv) hace que
    el Regular externo entre sin depender de catálogos viejos.
    """
    kag = _scan_folder_dataset(EXTERNAL_DIR, "kaggle")
    own = _scan_folder_dataset(RAW_DIR, "propio")

    pub = scan_public(PUBLIC_DIR, PROJECT_ROOT)

    df = pd.concat([d for d in (kag, own, pub) if len(d)], ignore_index=True)
    exists = df["abs_path"].map(lambda p: p.exists())
    n_missing = int((~exists).sum())
    if n_missing:
        print(f"[clean] {n_missing} archivos no encontrados -> descartados")
    df = df[exists].reset_index(drop=True)
    heic = [p for p in RAW_DIR.rglob("*") if p.suffix.lower() in HEIF_EXTS and p.suffix.lower() not in IMAGE_EXTS]
    if heic:
        print(f"ADVERTENCIA: {len(heic)} fotos HEIC ignoradas; instale pillow-heif.")
    if own.empty or kag.empty:
        raise FileNotFoundError(
            "Faltan imágenes en data/raw o data/external con la estructura "
            "'<Good|Regular|Bad> Quality_Fruits/<Fruta>_<Calidad>/' (ver data/README.md).")
    print(f"[load] Kaggle={(df['source']=='kaggle').sum()} | "
          f"Propio={(df['source']=='propio').sum()} | Públicos={len(pub)} | Total={len(df)}")
    print(pd.crosstab(df["quality"], df["source"]).to_string())
    return df


def regenerate_labels_csv(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Regenera `data/annotations/labels.csv` con UN solo esquema, limpio.

    Esquema: [path, quality, quality_idx, fruit, source]. Refleja el catálogo
    combinado escaneado (3 clases, sin Mixed). Reemplaza el labels.csv antiguo
    que tenía esquema doble y rutas muertas (data/own inexistente).
    """
    if df is None:
        df = load_combined_labels()
    out = df[["path", "quality", "fruit", "source"]].copy()
    out["quality_idx"] = out["quality"].map(QUALITY_TO_IDX)
    out = out[["path", "quality", "quality_idx", "fruit", "source"]]
    out.to_csv(LABELS_CSV, index=False)
    print(f"[labels] {LABELS_CSV} regenerado: {len(out)} filas, esquema único")
    return out


def cap_by_group(df: pd.DataFrame, cap: int, keys: list[str]) -> pd.DataFrame:
    """Limita cada celda `keys` a `cap` imágenes tomando grupos completos en orden
    aleatorio; solo el último grupo de cada celda se recorta."""
    parts = []
    for _, cell in df.groupby(keys):
        if len(cell) > cap:
            order = pd.Series(cell["group_id"].unique()).sample(frac=1, random_state=SEED)
            rank = cell["group_id"].map({g: i for i, g in enumerate(order)})
            cell = cell.assign(_r=rank).sample(frac=1, random_state=SEED).sort_values(
                "_r", kind="stable").head(cap).drop(columns="_r")
        parts.append(cell)
    return pd.concat(parts)


def apply_cap(df: pd.DataFrame, cap: int = CAP_PER_FRUIT_QUALITY,
              cap_per_source: int | None = None) -> pd.DataFrame:
    """Submuestrea para que ninguna fruta ni fuente domine una clase.

    1. Si `cap_per_source` está definido, limita cada (fruta × calidad × fuente).
       Reduce la confusión fuente-clase: sin este tope, una clase puede venir casi
       toda de una sola fuente y el modelo aprende la fuente en vez de la calidad.
    2. Limita cada (fruta × calidad) a `cap` ejemplos (evita, p. ej., que
       Pomegranate_Good domine Premium, hallazgo del EDA §2.3).
    """
    if "group_id" in df:
        if cap_per_source is not None:
            df = cap_by_group(df, cap_per_source, ["fruit", "quality", "source"])
        df = cap_by_group(df, cap, ["fruit", "quality"])
        return df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    if cap_per_source is not None:
        df = pd.concat([g.sample(min(len(g), cap_per_source), random_state=SEED)
                        for _, g in df.groupby(["fruit", "quality", "source"])])
    parts = []
    for _, grp in df.groupby(["fruit", "quality"]):
        if len(grp) > cap:
            grp = grp.sample(cap, random_state=SEED)
        parts.append(grp)
    return pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)


def drop_augmented_outside_train(df: pd.DataFrame) -> pd.DataFrame:
    """Las copias aumentadas no son observaciones: fuera de val, test y externa."""
    aug = df["abs_path"].map(is_augmented)
    return df[~aug | (df["split"] == "train")].reset_index(drop=True)


def stratified_split(df: pd.DataFrame) -> pd.DataFrame:
    """Asigna columna `split` estratificando por calidad (split simple por imagen).

    ⚠️ No usar si el dataset tiene casi-duplicados: provoca fuga de datos.
    Conservada para comparación; el pipeline usa `grouped_split`.
    """
    train_val, test = train_test_split(
        df, test_size=TEST_RATIO, stratify=df["quality"], random_state=SEED
    )
    val_size = VAL_RATIO / (1.0 - TEST_RATIO)
    train, val = train_test_split(
        train_val, test_size=val_size, stratify=train_val["quality"],
        random_state=SEED,
    )
    df = df.copy()
    df.loc[train.index, "split"] = "train"
    df.loc[val.index, "split"] = "val"
    df.loc[test.index, "split"] = "test"
    return df


def grouped_split(df: pd.DataFrame, external_ratio: float = 0.0) -> pd.DataFrame:
    """Split por grupo de las fuentes corrientes, más las de seguimiento.

    Las de `FOLLOW_UP_SOURCES` repiten las mismas frutas durante semanas: solo entrenan,
    salvo la temporada posterior de otros ejemplares, que va a prueba. `group_id` sigue
    siendo la sesión, que es lo que pesa al entrenar; `cv_group` une todas las sesiones de
    una fruta para que la validación cruzada tampoco las reparta.
    """
    follow = df["source"].isin(FOLLOW_UP_SOURCES) if "source" in df else pd.Series(False, df.index)
    if not follow.any():
        return _split_by_group(df, external_ratio).assign(cv_group=lambda d: d["group_id"])
    base = _split_by_group(df[~follow], external_ratio) if (~follow).any() else df[~follow].assign(split=None)
    extra = df[follow].copy()
    since = [FOLLOW_UP_SOURCES[s].get(f, "99999999") for s, f in zip(extra["source"], extra["fruit"])]
    days = [capture_day(p) or "" for p in extra["abs_path"]]
    extra["split"] = np.where([d >= c for d, c in zip(days, since)], "test", "train")
    # Un parecido con otra fuente o con la otra temporada se resuelve a favor de la evaluación limpia.
    extra = extra[~extra["group_id"].isin(base["group_id"])]
    spans = extra.groupby("group_id")["split"].transform("nunique")
    extra = extra[spans == 1]
    out = pd.concat([base, extra]).sort_index()
    out["cv_group"] = out["group_id"]
    train = out["source"].isin(FOLLOW_UP_SOURCES) & out["split"].eq("train")
    out.loc[train, "cv_group"] = (out[train].groupby(["source", "fruit"]).ngroup()
                                  + int(df["group_id"].max()) + 1)
    return out


def _split_by_group(df: pd.DataFrame, external_ratio: float = 0.0) -> pd.DataFrame:
    """Split 70/15/15 POR GRUPO (anti-fuga) y estratificado por fruta y calidad.

    Cada `group_id` (conjunto de casi-duplicados) se asigna **entero** a una sola
    partición. La asignación se hace a nivel de GRUPO, estratificando por la clase
    representativa del grupo (su moda). Esto es robusto incluso si un grupo de
    casi-duplicados abarca imágenes de distinta clase (caso raro pero posible en el
    dataset combinado): el grupo completo va a un único split → cero fuga.
    """
    if STABLE_SPLIT:
        return hash_split(df, external_ratio)
    df = df.copy()
    df["split"] = None

    # Clase representativa y un orden reproducible por grupo.
    grp_quality = df.groupby("group_id")["quality"].agg(lambda s: s.mode().iat[0])
    rng = np.random.RandomState(SEED)

    # Grupos formados solo por fotos propias, candidatos a la prueba externa.
    own_only = set()
    if external_ratio > 0 and "source" in df:
        mine_only = df["source"].eq("propio")
        if "abs_path" in df:
            mine_only &= ~df["abs_path"].map(is_augmented)
        is_own = mine_only.groupby(df["group_id"]).all()
        own_only = set(is_own[is_own].index)

    # Estratos fruta × calidad. Un grupo sin ninguna foto original solo sirve para entrenar.
    stratum = grp_quality
    if "fruit" in df:
        stratum = df.groupby("group_id")["fruit"].first() + "|" + grp_quality
    copies_only = set()
    if "abs_path" in df:
        copies = df["abs_path"].map(is_augmented).groupby(df["group_id"]).all()
        copies_only = set(copies[copies].index)
        df.loc[df["group_id"].isin(copies_only), "split"] = "train"

    for cls in stratum.unique():
        gids = stratum[stratum == cls].index.to_numpy(copy=True)
        gids = np.array([g for g in gids if g not in copies_only])
        rng.shuffle(gids)
        mine = [g for g in gids if g in own_only]
        external = set(mine[:int(round(len(mine) * external_ratio))])
        df.loc[df["group_id"].isin(external), "split"] = "external"
        gids = np.array([g for g in gids if g not in external])
        n = len(gids)
        n_test = int(round(n * TEST_RATIO))
        n_val = int(round(n * VAL_RATIO))
        if n >= 4:                       # toda fruta y calidad se valida y se prueba
            n_test, n_val = max(n_test, 1), max(n_val, 1)
        test_g = set(gids[:n_test])
        val_g = set(gids[n_test:n_test + n_val])
        train_g = set(gids[n_test + n_val:])
        for split, gset in (("train", train_g), ("val", val_g), ("test", test_g)):
            df.loc[df["group_id"].isin(gset), "split"] = split
    return df


def hash_split(df: pd.DataFrame, external_ratio: float = 0.0) -> pd.DataFrame:
    """Partición por grupo estable ante datos nuevos (ver `STABLE_SPLIT`)."""
    def unit(text: str) -> float:
        return int(hashlib.sha256(f"{SEED}|{text}".encode()).hexdigest()[:12], 16) / 16 ** 12

    df = df.copy()
    names = df["abs_path"].map(lambda p: Path(str(p)).name)
    anchor = names.groupby(df["group_id"]).transform("min")
    own = (df["source"].eq("propio") & ~df["abs_path"].map(is_augmented)).groupby(df["group_id"]).transform("all")
    u = anchor.map(unit)
    df["split"] = np.select([u < TEST_RATIO, u < TEST_RATIO + VAL_RATIO], ["test", "val"], "train")
    df.loc[own & anchor.map(lambda a: unit("externa|" + a) < external_ratio), "split"] = "external"
    return df


def estimate_sizes(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula diámetro normalizado por imagen y asigna clase de tamaño.

    Los umbrales (terciles) se aprenden SOLO con el split de entrenamiento para
    evitar fuga de información, y se aplican a val/test.
    """
    from tqdm.auto import tqdm

    diam = df["source_diameter"].tolist() if "source_diameter" in df else []
    for p in tqdm(df["abs_path"] if not diam else [], desc="segmentando"):
        img = load_image_rgb(p)
        diam.append(segment_fruit(img, fix_polarity=SEGMENT_FIX_POLARITY).diameter_norm
                    if img is not None else float("nan"))
    df = df.copy()
    df["diameter_norm"] = diam

    train_diam = df.loc[df["split"] == "train", "diameter_norm"].dropna().values
    thresholds = compute_size_thresholds(train_diam)
    df["size"] = df["diameter_norm"].map(
        lambda d: assign_size_class(d, thresholds) if pd.notna(d) else "Mediano"
    )
    df.attrs["size_thresholds"] = thresholds
    return df


def build_mixed_enrichment(thresholds: tuple[float, float]) -> pd.DataFrame:
    """Segmenta la carpeta Mixed en frutas individuales y las re-etiqueta por daño.

    Cada recorte se guarda en disco y se devuelve como fila lista para añadir a
    TRAIN (nunca val/test). Cumple el requisito del enunciado de segmentar Mixed
    y enriquece el dataset sin meter etiquetas derivadas de color en la evaluación.
    """
    import cv2
    from tqdm.auto import tqdm

    mixed_dir = EXTERNAL_DIR / MIXED_DIRNAME
    if not mixed_dir.exists():
        print(f"[mixed] carpeta no encontrada: {mixed_dir} -> sin enriquecimiento")
        return pd.DataFrame()

    crops_root = PROCESSED_DIR / "mixed_crops"
    root = PROCESSED_DIR.parents[1]                  # raíz del repo (para rutas relativas)
    rows = []
    img_paths = [p for p in mixed_dir.rglob("*")
                 if p.suffix.lower() in _IMG_EXTS and p.is_file()]
    for p in tqdm(img_paths, desc="mixed-seg"):
        fruit = p.parent.name.split("_")[0]
        img = load_image_rgb(p)
        if img is None:
            continue
        for k, inst in enumerate(segment_instances(img, allow_multiple=True,
                                                   min_area_ratio=MIXED_MIN_AREA_RATIO,
                                                   fruit_name=fruit)):
            quality = assign_quality_by_damage(inst["damage_pct"],
                                               DAMAGE_PREMIUM_MAX, DAMAGE_STANDARD_MAX)
            out_dir = crops_root / quality / fruit
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"{p.stem}__seg{k:02d}.png"
            imwrite(out_path, cv2.cvtColor(inst["crop_rgb"], cv2.COLOR_RGB2BGR))
            rows.append({
                "path": str(out_path.relative_to(root)),
                "quality": quality, "fruit": fruit, "source": "mixed_seg",
                "diameter_norm": inst["diameter_norm"],
                "size": assign_size_class(inst["diameter_norm"], thresholds),
            })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # Cap por fruta×calidad para que el enriquecimiento no domine ninguna clase.
    parts = [g.sample(min(len(g), CAP_MIXED_PER_FRUIT_QUALITY), random_state=SEED)
             for _, g in df.groupby(["fruit", "quality"])]
    df = pd.concat(parts).reset_index(drop=True)
    df["split"] = "train"
    df["quality_idx"] = df["quality"].map(QUALITY_TO_IDX)
    print(f"[mixed] {len(df)} recortes de enriquecimiento añadidos a train")
    print(df["quality"].value_counts().to_dict())
    return df


def size_thresholds_by_fruit(df: pd.DataFrame, min_n: int = 30) -> dict:
    """Terciles del diámetro por fruta, aprendidos en train.

    Las frutas con menos de `min_n` imágenes usan los terciles globales.
    """
    tr = df[(df["split"] == "train") & df["diameter_norm"].notna()]
    overall = compute_size_thresholds(tr["diameter_norm"].values)
    return {fruit: list(compute_size_thresholds(g["diameter_norm"].values)
                        if len(g) >= min_n else overall)
            for fruit, g in tr.groupby("fruit")}


def group_images(df: pd.DataFrame):
    """group_id por casi-duplicados, copias giradas y ráfagas por hora de captura."""
    times = [None if pd.isna(t) else t for t in df["captured_at"]]
    # La calidad también separa: `banana_001` de Regular y de Bad son frutas distintas.
    folders = (df["source"] + "|" + df["fruit"] + "|" + df["quality"]).tolist()
    # En los conjuntos de seguimiento la unidad es la sesión: un día por carpeta.
    keys = [f"{folder}|{capture_day(p) if s in FOLLOW_UP_SOURCES else identity_key(p)}"
            for folder, s, p in zip(folders, df["source"], df["abs_path"])]
    return assign_groups(df["abs_path"].tolist(), times=times, folders=folders,
                         blocks=df["fruit"].tolist(), keys=keys)


def limit_per_group(df: pd.DataFrame, limit: int = MAX_PER_GROUP) -> pd.DataFrame:
    """Deja como máximo `limit` fotos por grupo, primero las originales.

    Doscientos cuadros de un video son una sola fruta: sin este límite ocuparían el
    tope de su celda y dejarían fuera a otras frutas.
    """
    order = df.sample(frac=1, random_state=SEED)
    order = order.assign(_aug=order["abs_path"].map(is_augmented)).sort_values("_aug", kind="stable")
    keep = order.groupby("group_id").cumcount() < limit
    return df.loc[sorted(order.index[keep])].reset_index(drop=True)


def purge_neighbors(df: pd.DataFrame, seconds: float = PURGE_SECONDS) -> pd.DataFrame:
    """Quita de val y test las fotos tomadas a menos de `seconds` de otra partición.

    Los grupos cortan donde hay una pausa; si la misma fruta siguió después de la
    pausa, sus dos mitades podrían quedar en particiones distintas. Con este margen
    no se evalúa con ellas.
    """
    drop = np.zeros(len(df), bool)
    split, time = df["split"].to_numpy(), df["captured_at"].to_numpy(dtype=float)
    for idx in df.reset_index(drop=True).groupby(["source", "fruit", "quality"]).indices.values():
        idx = idx[~np.isnan(time[idx])]
        for target, others in (("test", ("train",)), ("val", ("train", "test")), ("external", ("train", "val", "test"))):
            mine = idx[split[idx] == target]
            ref = np.sort(time[idx[np.isin(split[idx], others) & ~drop[idx]]])
            if not len(mine) or not len(ref):
                continue
            pos = np.searchsorted(ref, time[mine])
            gap = np.minimum(np.abs(time[mine] - ref[np.clip(pos - 1, 0, len(ref) - 1)]),
                             np.abs(time[mine] - ref[np.clip(pos, 0, len(ref) - 1)]))
            drop[mine[gap <= seconds]] = True
    if drop.any():
        print("[margen] retiradas por cercanía en el tiempo:", df.loc[drop, "split"].value_counts().to_dict())
    return df[~drop].reset_index(drop=True)


def relabel_third_party(df: pd.DataFrame) -> pd.DataFrame:
    """Las imágenes públicas copiadas en `data/raw` pasan a la fuente `terceros`:
    no cuentan como propias ni entran a la prueba externa."""
    df = df.copy()
    df.loc[df["source"].eq("propio") & df["abs_path"].map(is_third_party), "source"] = "terceros"
    return df


def use_clean_images(df: pd.DataFrame, report=CLEAN_REPORT, root=PROJECT_ROOT) -> pd.DataFrame:
    """Cambia cada imagen por su versión con la fruta aislada y quita las descartadas.

    Se llama después de agrupar: los casi-duplicados se buscan en los originales,
    donde el fondo distingue mejor las tomas. El tamaño viene del informe porque el
    recorte pierde la escala de la foto.
    """
    if not report.exists():
        return df
    table = pd.read_csv(report).drop_duplicates("source", keep="last").set_index("source")
    keys = [Path(p).resolve().relative_to(root.resolve()).as_posix() for p in df["abs_path"]]
    pending = [k for k in keys if k not in table.index]
    if pending:
        raise RuntimeError(f"{len(pending)} imágenes sin limpiar; ejecute scripts/clean_images.py")
    rows = table.loc[keys]
    ok = rows["ok"].to_numpy() == 1
    print("[clean] descartadas:", rows.loc[~ok, "reason"].value_counts().to_dict())
    out = df[ok].copy()
    out["original"] = out["path"]
    out["path"] = rows.loc[ok, "clean"].to_numpy()
    out["abs_path"] = [(root / p).resolve() for p in out["path"]]
    out["source_diameter"] = rows.loc[ok, "diameter_norm"].to_numpy()
    return out.reset_index(drop=True)


def prepare_table(df: pd.DataFrame) -> pd.DataFrame:
    """Grupos sobre TODOS los datos, después topes, partición y filtro de aumentadas.

    Agrupar antes de submuestrear evita que se pierdan las tomas intermedias que
    encadenan una ráfaga.
    """
    df = relabel_third_party(df)
    df["family"] = df["abs_path"].map(capture_family)
    df["captured_at"] = pd.to_numeric(df["abs_path"].map(capture_time), errors="coerce")
    df["group_id"] = group_images(df)
    df = limit_per_group(use_clean_images(df))
    df = apply_cap(df, CAP_PER_FRUIT_QUALITY, CAP_PER_FRUIT_QUALITY_SOURCE)
    df = grouped_split(df, OWN_EXTERNAL_RATIO)
    return purge_neighbors(drop_augmented_outside_train(df))


def build_manifests(with_size: bool = True) -> pd.DataFrame:
    """Pipeline completo. Devuelve el DataFrame y guarda los manifests."""
    df = load_combined_labels()
    regenerate_labels_csv(df)          # labels.csv limpio (un solo esquema)
    df, dropped = audit(df)
    print("[audit] excluidas:", dropped["motivo"].value_counts().to_dict() or "ninguna")
    dropped[["path", "quality", "fruit", "source", "motivo"]].to_csv(
        PROCESSED_DIR / "excluded.csv", index=False)
    df = prepare_table(df)
    thresholds = (float("nan"), float("nan"))
    if with_size:
        df = estimate_sizes(df)
        # Capturar los umbrales explícitamente (df.attrs no sobrevive a concat).
        thresholds = compute_size_thresholds(
            df.loc[df["split"] == "train", "diameter_norm"].dropna().values)
    else:
        df["diameter_norm"] = float("nan")
        df["size"] = "Mediano"

    df["quality_idx"] = df["quality"].map(QUALITY_TO_IDX)

    # Enriquecimiento Mixed (segmentado) -> SOLO train.
    # Con fruta aislada no se usa Mixed: sus recortes conservan el fondo original.
    if with_size and INCLUDE_MIXED_ENRICHMENT and not CLEAN_REPORT.exists():
        mixed = build_mixed_enrichment(thresholds)
        if not mixed.empty:
            mixed["group_id"] = range(int(df["group_id"].max()) + 1,
                                      int(df["group_id"].max()) + 1 + len(mixed))
            mixed["abs_path"] = mixed["path"].map(resolve_path)
            both = pd.concat([df, mixed], ignore_index=True)
            groups = assign_groups(both["abs_path"].tolist(), blocks=both["fruit"].tolist())
            evaluated = set(groups[:len(df)][df["split"].ne("train").to_numpy()])
            keep = [g not in evaluated for g in groups[len(df):]]
            print(f"[mixed] descartados por parecerse a imágenes de evaluación: {len(mixed) - sum(keep)}")
            df = pd.concat([df, mixed[keep]], ignore_index=True)

    by_fruit = {}
    if with_size:
        by_fruit = size_thresholds_by_fruit(df[df["source"] != "mixed_seg"])
        df["size"] = [assign_size_class(d, tuple(by_fruit.get(f, thresholds))) if pd.notna(d) else "Mediano"
                      for f, d in zip(df["fruit"], df["diameter_norm"])]

    df.attrs["size_thresholds"] = thresholds

    # Guardar un manifest por split con la ruta relativa original (portable).
    cols = ["path", "quality", "quality_idx", "fruit", "source", "size",
            "diameter_norm", "group_id", "cv_group", "split", "original"]
    if "original" not in df:
        df["original"] = df["path"]
    df["original"] = df["original"].fillna(df["path"])
    df["cv_group"] = df["cv_group"].fillna(df["group_id"]).astype(int)
    for split in ("train", "val", "test", "external"):
        sub = df.loc[df["split"] == split, cols]
        sub.to_csv(PROCESSED_DIR / f"manifest_{split}.csv", index=False)
    # Persistir los umbrales de tamaño para reutilizarlos con imágenes nuevas.
    if with_size:
        import json
        (PROCESSED_DIR / "size_thresholds.json").write_text(
            json.dumps({"q33": thresholds[0], "q66": thresholds[1]}))
        (PROCESSED_DIR / "size_thresholds_by_fruit.json").write_text(
            json.dumps(by_fruit))
    (PROCESSED_DIR / "clean_config.json").write_text(
        '{"clean": %s}' % ("true" if CLEAN_REPORT.exists() else "false"))
    # Invalidar el cache de features: los manifests cambiaron y las features
    # cacheadas (.npy) quedarían desalineadas con las nuevas particiones.
    for f in (list(PROCESSED_DIR.glob("X_*.npy")) + list(PROCESSED_DIR.glob("y_*.npy"))
              + list(PROCESSED_DIR.glob("keep_*.npy"))):
        f.unlink()
    print(f"[build] manifests guardados en {PROCESSED_DIR} (cache de features invalidado)")
    return df


def load_manifest(split: str) -> pd.DataFrame:
    """Carga un manifest y añade la columna `abs_path` resuelta."""
    df = pd.read_csv(PROCESSED_DIR / f"manifest_{split}.csv")
    df["abs_path"] = df["path"].map(resolve_path)
    return df


def load_size_thresholds() -> tuple[float, float]:
    """Lee los umbrales de tamaño aprendidos en train (build_manifests)."""
    import json
    d = json.loads((PROCESSED_DIR / "size_thresholds.json").read_text())
    return d["q33"], d["q66"]


def build_own_manifest(raw_dir=None) -> pd.DataFrame:
    """Construye el manifest OOD a partir de `data/annotations/labels_own.csv`.

    Para CADA imagen propia:
      - resuelve su ruta en `data/raw/` (o `raw_dir`),
      - estima el tamaño con los MISMOS umbrales aprendidos en train,
      - mapea la calidad anotada a su índice.
    Las imágenes propias se usan SOLO para evaluación (test OOD), nunca para
    entrenar, así que no se tocan los modelos.
    """
    from src.config import ANNOTATIONS_DIR, DATA_DIR
    raw_dir = DATA_DIR / "raw" if raw_dir is None else raw_dir

    own = pd.read_csv(ANNOTATIONS_DIR / "labels_own.csv")
    own = own[own["quality"].isin(QUALITY_CLASSES)].copy()
    own["abs_path"] = own["filename"].map(lambda f: (raw_dir / f).resolve())
    exists = own["abs_path"].map(lambda p: p.exists())
    if (~exists).any():
        print(f"[own] {int((~exists).sum())} archivos no encontrados en {raw_dir}")
    own = own[exists].reset_index(drop=True)

    thr = load_size_thresholds()
    diam, size = [], []
    for p in own["abs_path"]:
        img = load_image_rgb(p)
        d = (segment_fruit(img, fix_polarity=SEGMENT_FIX_POLARITY).diameter_norm
             if img is not None else float("nan"))
        diam.append(d)
        size.append(assign_size_class(d, thr) if pd.notna(d) else "Mediano")
    own["diameter_norm"] = diam
    own["size_pred"] = size                      # tamaño estimado por segmentación
    own["quality_idx"] = own["quality"].map(QUALITY_TO_IDX)
    own["path"] = own["abs_path"].map(str)
    own.to_csv(PROCESSED_DIR / "manifest_own.csv", index=False)
    print(f"[own] manifest_own.csv con {len(own)} imágenes -> {PROCESSED_DIR}")
    return own
