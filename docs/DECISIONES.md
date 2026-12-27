# Registro de decisiones de diseño

| Tema | Decisión | Cómo se verifica |
|---|---|---|
| Archivos inválidos | Excluir ilegibles, muy pequeños, casi negros, quemados, sin color, con marca de IA, copias exactas y etiquetas contradictorias | `data/processed/excluded.csv` |
| Fuga entre particiones | Agrupar por dHash confirmado con píxeles, copias giradas o volteadas, casi igualdad de píxeles, cuadros de un mismo video y ráfagas con 10 s o menos entre tomas; máximo 20 fotos por grupo y margen de 30 s entre particiones | Galería y sensibilidad (notebook 3); CV agrupada frente a no agrupada (notebook 4) |
| Fuente y clase | Tope por fruta, calidad y fuente; V de Cramér; variante con pesos por fuente; leave-one-source-out; AUC de fuente | Notebooks 3 a 5 |
| Prueba externa | 30 % de los grupos de fotos propias fuera de train, val y test | `manifest_external.csv` |
| Representación | HOG+HSV, descriptores interpretables o ambos; foto completa, solo fruta o CLAHE; elige validación, con ventaja mínima de 1 punto sobre la opción por defecto | `representation_val.csv` |
| Atajos | Modelos que solo ven borde, fondo, silueta o condiciones de captura | `shortcut_controls.csv` |
| Selección | Hiperparámetros por CV agrupada; variantes por validación; test al final | `test_log.json` registra cada apertura |
| Incertidumbre | Bootstrap por grupos, McNemar con corrección de Holm, intervalos de Wilson y Clopper-Pearson | Notebook 5 |
| Decisión | Temperatura y umbral ajustados en validación; abstención; regla de mínimo costo como aviso | Notebook 5 y aplicación |
| Mano y fondo | Segmentador preentrenado (YOLOE) que conserva solo la fruta, sobre blanco; se descartan las tapadas, borrosas o con menos de 64 px | `data/clean/report.csv` y hojas en `data/clean/review/` |
| Muesca del dedo | Relleno si es pequeña y muescas aleatorias en las tres clases al entrenar | Control de silueta (notebook 4) |
| Conjuntos públicos | Se añaden en `data/public/`; cada uno es una fuente. Madurez no se convierte en calidad | Leave-one-source-out (notebook 5) |
| Seguimiento de una fruta | AgriFreshNET repite las mismas frutas durante semanas: solo entrena, salvo los bananos de enero de 2026, separados 50 días de los demás (duran 13 como máximo), que van a prueba | `FOLLOW_UP_SOURCES` y `tests/test_identity.py` |
| Escala ordinal | La CNN usa umbrales acumulados; los modelos clásicos, proyección unimodal | Notebook 5, sección 4.3 |
| Red neuronal | CNN simple, residual y MobileNetV2 ajustada; elige validación con tres semillas | `cnn_candidates_val.csv` |
| Frutas ajenas | Clase "otra" entrenada con Fruits-360 y especies de AgriFreshNET tomadas con celular, y umbral en validación; sin calidad si no se reconoce | `fruit_rejection.csv`, con especies no vistas |
| Variedades incompletas | Si una fruta y color no tiene al menos 10 frutas de cada calidad en entrenamiento, se pide revisión | `support.json` |
| Revisión humana | Umbral con error máximo certificado; la persona revisa solo el resto | Notebook 5, sección 5.2 |
| Tamaño | Terciles globales y por fruta sobre train; centímetros solo con medidas de referencia | Notebooks 3 y 5 |

## Alternativas implementadas como comparación

Se miden en validación y no cambian el modelo elegido: fruta en *one-hot* y un modelo por fruta, pesos por celda, *gray world*,
nitidez igualada, CV anidada (notebook 4) y U2-Net frente a Otsu si se instala `rembg`
(notebook 3). La aplicación ofrece varias frutas por foto, video (`src/app/live.py`),
medida en centímetros con una moneda y etiquetado ciego (`src/app/label.py`).

## Alternativas no implementadas

| Alternativa | Razón |
|---|---|
| Detector propio de frutas | Requiere cajas anotadas que no existen en los datos; se usa uno preentrenado solo para recortar |
| Marcador de referencia impreso (ArUco) | Requiere un montaje de captura que no existe en los datos |

## Sin validar con fotos reales

La separación de varias frutas, la detección de la moneda y la corrección de perspectiva
solo se han probado con imágenes sintéticas. El umbral de píxel de los grupos tampoco se
ha calibrado con los datos reales. El rechazo de frutas desconocidas no rechazó ninguna de
las 8 imágenes de ruido de la prueba sintética.
