# Registro de decisiones de diseño

| Tema | Decisión | Cómo se verifica |
|---|---|---|
| Archivos inválidos | Excluir ilegibles, muy pequeños, casi negros, quemados, sin color, con marca de IA, copias exactas y etiquetas contradictorias | `data/processed/excluded.csv` |
| Fuga entre particiones | Agrupar por dHash confirmado con píxeles, copias giradas o volteadas, casi igualdad de píxeles y ráfagas de hasta 3 s | Galería y sensibilidad (notebook 3); CV agrupada frente a no agrupada (notebook 4) |
| Fuente y clase | Tope por fruta, calidad y fuente; V de Cramér; variante con pesos por fuente; leave-one-source-out; AUC de fuente | Notebooks 3 a 5 |
| Prueba externa | 30 % de los grupos de fotos propias fuera de train, val y test | `manifest_external.csv` |
| Representación | HOG+HSV, descriptores interpretables o ambos; foto completa, solo fruta o CLAHE; elige validación, con ventaja mínima de 1 punto sobre la opción por defecto | `representation_val.csv` |
| Atajos | Modelos que solo ven borde, fondo, silueta o condiciones de captura | `shortcut_controls.csv` |
| Selección | Hiperparámetros por CV agrupada; variantes por validación; test al final | `test_log.json` registra cada apertura |
| Incertidumbre | Bootstrap por grupos, McNemar con corrección de Holm, intervalos de Wilson y Clopper-Pearson | Notebook 5 |
| Decisión | Temperatura y umbral ajustados en validación; abstención; regla de mínimo costo como aviso | Notebook 5 y aplicación |
| Tamaño | Terciles globales y por fruta sobre train; centímetros solo con medidas de referencia | Notebooks 3 y 5 |

## Alternativas implementadas como comparación

Se miden en validación y no cambian el modelo elegido: red multitarea, ajuste fino de
MobileNetV2, fruta en *one-hot* y un modelo por fruta, pesos por celda, *gray world*,
nitidez igualada, CV anidada (notebook 4) y U2-Net frente a Otsu si se instala `rembg`
(notebook 3). La aplicación ofrece varias frutas por foto, video (`src/app/live.py`),
medida en centímetros con una moneda y etiquetado ciego (`src/app/label.py`).

## Alternativas no implementadas

| Alternativa | Razón |
|---|---|
| Detector entrenado (YOLO) | Requiere cajas anotadas que no existen en los datos |
| Marcador de referencia impreso (ArUco) | Requiere un montaje de captura que no existe en los datos |

## Sin validar con fotos reales

La separación de varias frutas, la detección de la moneda y la corrección de perspectiva
solo se han probado con imágenes sintéticas. El umbral de píxel de los grupos tampoco se
ha calibrado con los datos reales. El rechazo de frutas desconocidas no rechazó ninguna de
las 8 imágenes de ruido de la prueba sintética.
