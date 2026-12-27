"""
Configuración central del proyecto FruitVision
==============================================
Punto único de verdad para rutas, constantes y parámetros reproducibles.
Importar desde cualquier notebook/módulo:

    from src.config import (PROJECT_ROOT, QUALITY_CLASSES, SEED, ...)

Todas las rutas son absolutas y se derivan de la ubicación de este archivo,
de modo que funcionan igual desde un notebook (sin importar su profundidad)
o desde un script.
"""

from __future__ import annotations

from pathlib import Path

# Rutas base
# src/config.py -> parents[1] es la raíz del repositorio.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
EXTERNAL_DIR = DATA_DIR / "external"          # Dataset Kaggle (no versionado)
RAW_DIR = DATA_DIR / "raw"                    # Dataset propio (recolección del grupo)
PROCESSED_DIR = DATA_DIR / "processed"        # Manifests y features cacheados
ANNOTATIONS_DIR = DATA_DIR / "annotations"    # labels.csv, labels_own.csv

MODELS_DIR = PROJECT_ROOT / "models" / "saved"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

LABELS_CSV = ANNOTATIONS_DIR / "labels.csv"
PUBLIC_DIR = DATA_DIR / "public"              # Otros conjuntos públicos (src/data/public.py)
CLEAN_DIR = DATA_DIR / "clean"                # Fruta aislada (scripts/clean_images.py)
CLEAN_REPORT = CLEAN_DIR / "report.csv"

# Crear directorios de salida si no existen (idempotente).
for _d in (PROCESSED_DIR, MODELS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Reproducibilidad
SEED: int = 42

# Clases del problema
# Calidad: 3 categorías (cumple el mínimo "3 o más" del enunciado).
# Premium  <- carpetas Good
# Estándar <- carpetas Regular (1 fruta por foto)
# Descarte <- carpetas Bad
QUALITY_CLASSES: list[str] = ["Premium", "Estándar", "Descarte"]
QUALITY_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(QUALITY_CLASSES)}

# Mapeo de carpetas de calidad -> clase del proyecto.
# Good    -> Premium       (1 fruta por foto)
# Regular -> Estándar      (1 fruta por foto)
# Bad     -> Descarte      (1 fruta por foto)
# La carpeta Kaggle "Mixed" NO equivale a una clase intermedia (varias frutas por
# foto, fondo no uniforme): se EXCLUYE de val/test y solo se usa, segmentada y
# re-etiquetada por daño, como enriquecimiento de TRAIN (ver más abajo).
FOLDER_QUALITY_MAP: dict[str, str] = {
    "Good": "Premium",
    "Regular": "Estándar",
    "Bad": "Descarte",
}

# Tamaño: derivado por segmentación (diámetro en píxeles normalizados).
SIZE_CLASSES: list[str] = ["Pequeño", "Mediano", "Grande"]

# Parámetros de preparación de datos
# Cap por (fruta × calidad): evita que una sola fruta domine una clase
# (p. ej. Pomegranate_Good inflaba Premium, hallazgo del EDA §2.3) y reduce el
# desbalanceo. El residual se corrige con class_weight='balanced'.
# True: cada grupo va a su partición según un hash de su primer archivo. Añadir
# fotos no mueve las ya asignadas, a cambio de proporciones solo aproximadas.
STABLE_SPLIT: bool = False

CAP_PER_FRUIT_QUALITY: int = 400
# Tope adicional por (fruta × calidad × fuente): reduce la confusión fuente-clase.
# None desactiva el tope (comportamiento del proyecto original).
CAP_PER_FRUIT_QUALITY_SOURCE: int | None = 200

# Enriquecimiento con la carpeta Mixed (segmentación multi-fruta)
# La carpeta Kaggle "Mixed" tiene varias frutas por foto. La segmentamos en
# recortes individuales y los re-etiquetamos por daño (heurística de color; ver docs/AUDITORIA_Y_CORRECCIONES.md). Se usan SOLO
# como enriquecimiento de TRAIN (nunca val/test) para no introducir etiquetas
# derivadas de color en la evaluación (evita métricas circulares).
INCLUDE_MIXED_ENRICHMENT: bool = True
MIXED_DIRNAME: str = "Mixed Qualit_Fruits"          # nombre real en el dataset Kaggle
CAP_MIXED_PER_FRUIT_QUALITY: int = 150              # tope de recortes Mixed por fruta×clase
DAMAGE_PREMIUM_MAX: float = 2.0                      # umbral de daño (%) para Premium
DAMAGE_STANDARD_MAX: float = 18.0                   # umbral de daño (%) para Estándar
MIXED_MIN_AREA_RATIO: float = 0.01                  # área mínima de contorno (fracción)

# Fotos por grupo (misma fruta o ráfaga) que entran al conjunto.
MAX_PER_GROUP: int = 20
# Margen entre particiones: en val, test y externa no se usan fotos tomadas a menos
# de estos segundos de una foto de otra partición.
PURGE_SECONDS: float = 30.0
# Conjuntos que fotografían las mismas frutas durante días. Solo entrenan, salvo las
# fotos desde la fecha indicada: están separadas de las anteriores por más días de los
# que dura la fruta, así que son otros ejemplares y se usan como prueba.
FOLLOW_UP_SOURCES: dict[str, dict[str, str]] = {"agrifreshnet": {"Banana": "20260101"}}

# Split estratificado por calidad.
TRAIN_RATIO: float = 0.70
VAL_RATIO: float = 0.15
TEST_RATIO: float = 0.15

# Fracción de los grupos de fotos propias que se reserva como prueba externa: no
# entra en train, val ni test y solo se evalúa al final.
OWN_EXTERNAL_RATIO: float = 0.30

# Tamaños de imagen
FEATURE_IMG_SIZE: tuple[int, int] = (128, 128)  # Para HOG + histogramas (ML)
CNN_IMG_SIZE: tuple[int, int] = (128, 128)       # Entrada de las CNN entrenadas desde cero
TRANSFER_IMG_SIZE: int = 160                     # Entrada de MobileNetV2


# Despliegue y evaluación orientada al costo
# Si la confianza (probabilidad máxima) es menor que este umbral, la aplicación
# NO emite una clase: pide revisión humana ("No seguro").
LOW_CONFIDENCE_THRESHOLD: float = 0.60

# Matriz de costos ILUSTRATIVA (filas = clase real, columnas = predicha), en
# unidades relativas. Supuesto de diseño, no un dato medido: aceptar un Descarte
# como Premium (riesgo sanitario) cuesta 10 veces más que degradar un Premium a
# Estándar. Debe recalibrarse con precios y pérdidas reales de cada operación.
#                 Premium  Estándar  Descarte
COST_MATRIX: list[list[float]] = [
    [0.0, 1.0, 2.0],      # real Premium
    [1.5, 0.0, 1.0],      # real Estándar
    [10.0, 5.0, 0.0],     # real Descarte
]


# Segmentación: corregir la polaridad de Otsu (fondos claros uniformes devolvían la
# imagen completa como "fruta"). Los resultados se recalculan con este valor.
SEGMENT_FIX_POLARITY: bool = True

# Selección de modelos: pliegues de la validación cruzada agrupada.
CV_FOLDS: int = 5

# Potencia supuesta (W) para estimar la energía de cómputo. NO es una medición:
# debe reemplazarse por la lectura de un medidor si se dispone de uno.
ASSUMED_POWER_W: tuple[float, float] = (45.0, 100.0)

# Umbrales de aceptación definidos en la fase de negocio (criterios SMART).
TARGETS: dict[str, float] = {
    "accuracy": 0.88, "f1_macro": 0.85, "recall_descarte": 0.92, "latency_ms": 500.0,
}
