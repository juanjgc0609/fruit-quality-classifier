# Datos del proyecto

Los datos **no se versionan** (tamaño y licencia). Solo se versionan los CSV de `data/annotations/`.

```
data/
├── external/       FruitNet (Kaggle): Good Quality_Fruits, Bad Quality_Fruits, Mixed Qualit_Fruits
├── raw/            conjunto propio: <Good|Regular|Bad> Quality_Fruits/<Fruta>_<Good|Regular|Bad>/*
├── processed/      manifests y artefactos de la fase 3 (generados)
├── public/         otros conjuntos públicos: <nombre>/<carpetas con fruta y calidad>/*
├── external_unknown/  frutas ajenas al proyecto (scripts/get_unknown_fruits.py)
├── clean/          fruta aislada, informe y hojas de revisión (scripts/clean_images.py)
└── annotations/    labels.csv (etiquetas por imagen) y labels_own.csv (plantilla de anotación propia)
```

## Fuentes

| Fuente | Imágenes en `labels.csv` | Descripción |
|---|---|---|
| **Kaggle** (`ryandpark/fruit-quality-classification`) | 18 452 en `labels.csv` (Premium 10 596, Estándar 1068, Descarte 6788) | Seis especies (manzana, banano, guayaba, lima, naranja, granada) en carpetas Good, Regular y Bad con una fruta por foto. Su estructura de carpetas coincide con la de FruitNet (Meshram y Patil, 2022), que se cita como referencia del dataset; la licencia debe consultarse en la página de Kaggle. La carpeta Mixed (varias frutas por foto) **no** forma una clase y no está en `labels.csv` |
| **Conjunto propio** (`data/raw/`) | 6859 (Premium 1201, Estándar 4612, Descarte 1046) | Misma estructura de carpetas Good, Regular y Bad por fruta |

Descarga de FruitNet: <https://www.kaggle.com/datasets/ryandpark/fruit-quality-classification>

```bash
kaggle datasets download -d ryandpark/fruit-quality-classification
unzip fruit-quality-classification.zip -d data/external/
```

**Procedencia de `data/raw/`.** No todo lo que hay en la carpeta son fotos del equipo. Según los nombres de archivo en `labels.csv`:

| Familia de nombre | Imágenes | Clases | Qué es |
|---|---|---|---|
| `<fruta>_NNN_NNN` | 2924 | Estándar 2244, Descarte 680 | Copias giradas o volteadas de la imagen `<fruta>_NNN` (17 por imagen). Las de `.jpg` vienen de recortes pequeños de origen sin documentar; las de `.jpeg`, de fotos de teléfono |
| `r*_N_100` | ver `terceros` | Estándar | Imágenes de 100×100 con el formato de nombre de *Fruits-360* (Oltean, <https://github.com/fruits-360>, licencia del repositorio del autor) |
| `Captura de pantalla 2026-06-...` | 1765 | Estándar | Recortes ampliados de capturas de pantalla; los terminados en `_NNN` son copias giradas. Origen sin documentar |
| `foto_N` | 1131 | Premium 1127, Descarte 4 | Cuadros de un video por carpeta: una sola fruta girando en la mano (comprobado en manzana, guayaba y naranja). Cuentan como una fruta |
| `IMG_2023...` | 2414 | Premium 1405, Descarte 1009 | Granadas fotografiadas en 2023, antes del curso: se tratan como `terceros`; origen sin documentar |
| `..._aug_N` | 355 | Estándar 176, Descarte 179 | Copias aumentadas; origen sin documentar |
| `rotated_by_15_Screen Shot 2018-...` | 120 | Descarte | Conjunto público *Fruits fresh and rotten for classification* (sriramr, Kaggle) |
| WhatsApp y otros | 564 | Las tres | Origen sin documentar |

Consecuencias, que el código aplica o reporta:

1. Las imágenes de conjuntos públicos (incluido *Fruits-360*) pasan a la fuente `terceros`: se citan (<https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification>) y no entran a la prueba externa.
2. Las copias aumentadas solo se usan para entrenar.
3. La forma de adquisición está confundida con la calidad. El acierto sobre estas fotos no demuestra por sí solo que el modelo evalúe la fruta; ver la tabla familia por calidad de la fase 3 y la exactitud por familia de la fase 5. La corrección es fotografiar las tres clases con el mismo protocolo.

Protocolo para nuevas capturas: fruta aislada sobre fondo simple, luz natural difusa, una fruta por foto, las tres calidades en la misma sesión y con el mismo dispositivo, sin personas, permiso verbal del vendedor, y eliminación de metadatos con `src/data/privacy.py` antes de compartir (`sanitize_folder`).

## Conjuntos públicos adicionales

| Conjunto | Clases | Enlace |
|---|---|---|
| AgriFreshNET | Fresh, Semi-Fresh, Rotten: las tres clases en una misma fuente | doi:10.17632/42m5tb7yv9.1 |
| Fruits fresh and rotten for classification | Fresh, Rotten (manzana, banano, naranja) | <https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification> |
| Fresh and Stale Images of Fruits and Vegetables | Fresh, Stale | <https://www.kaggle.com/datasets/raghavrpotdar/fresh-and-stale-images-of-fruits-and-vegetables> |

**AgriFreshNET** (Risdin et al., 2026, CC BY 4.0). `Processed Data.zip` se descomprime en
`data/public/agrifreshnet/`. Contiene 14 160 imágenes de ocho especies, de las que 8943 son
copias aumentadas (`aug_N_...`) que no se usan. Quedan 785 naranjas y 677 bananos originales en
los tres niveles. De tomate, pepino, papaya, piña, berenjena y melón amargo se toman 120 fotos
de cada una para enseñar y medir "no reconocida". Las etiquetas son del autor según días desde
la cosecha, no según defectos: un banano *semi fresh* tiene bastantes manchas. Las naranjas
son verdes, distintas de las que se venden en Cali. Las mismas frutas se fotografían durante
semanas; ver la partición en el notebook 3.

El más útil es el que trae las tres clases: rompe la relación entre fuente y calidad que
existe cuando casi todo Estándar viene de un solo origen. Los nombres de carpeta se leen con
`src/data/public.py`; lo que no se puede interpretar se informa y no se usa. Verifique la
licencia de cada uno antes de usarlo.

## Formato de `annotations/labels.csv`

| Campo | Descripción |
|---|---|
| `path` | Ruta relativa a la raíz del proyecto (se resuelve con `src/data/paths.py`, que tolera rutas de Windows y nombres con acentos) |
| `quality` | Premium, Estándar o Descarte |
| `quality_idx` | 0, 1, 2 en el orden anterior |
| `fruit` | Especie (Apple, Banana, Guava, Lime, Orange, Pomegranate) |
| `source` | `kaggle` o `propio` (en los manifests también `terceros` y `mixed_seg`) |

## Criterios de etiquetado de calidad

| Clase | Carpeta de origen | Criterio visual (guía de anotación) |
|---|---|---|
| **Premium** | Good | Sin defectos visibles, color uniforme, forma regular |
| **Estándar** | Regular | Defectos menores (manchas pequeñas, color irregular), apta para consumo |
| **Descarte** | Bad | Deterioro visible: moho, podredumbre, golpes severos |

Las etiquetas son las de cada carpeta de origen; el repositorio no documenta cómo se asignaron las de Regular. No hay doble anotación ni medida de acuerdo entre anotadores, de modo que el ruido de etiqueta no está cuantificado (ver `docs/AUDITORIA_Y_CORRECCIONES.md`, limitación 4).

## Clases de tamaño

El tamaño **no** se anota: se calcula. Se segmenta la fruta (Otsu + morfología), se toma el diámetro del círculo de igual área y se divide entre la diagonal de la imagen para hacerlo invariante a la resolución. Los terciles del conjunto de entrenamiento (`q33 = 0,245`, `q66 = 0,372`) definen Pequeño, Mediano y Grande. Es una fracción del encuadre, no una medida en centímetros.

## Partición

Antes de partir se excluyen archivos inválidos, copias exactas y etiquetas contradictorias
(`src/data/audit.py`). Luego se limita por especie, clase y fuente, y se agrupan los
casi-duplicados, las copias giradas o volteadas, los cuadros de un video y las ráfagas
(`src/data/dedup.py`), con un máximo de 20 fotos por grupo. La partición 70/15/15 se hace
por grupo, estratificada por fruta y clase, con 30 s de margen entre particiones, con semilla 42. El 30 % de
los grupos formados solo por fotos propias se aparta como prueba externa. Ningún grupo
aparece en dos particiones.

Criterios y plantillas de anotación: [`docs/GUIA_ANOTACION.md`](../docs/GUIA_ANOTACION.md).
