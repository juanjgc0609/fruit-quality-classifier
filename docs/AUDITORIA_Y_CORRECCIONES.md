# Auditoría del repositorio: hallazgos, correcciones y limitaciones

Esta revisión contrastó el repositorio con los criterios de evaluación del proyecto final y con los errores más frecuentes observados en la revisión de otros equipos. Se separa lo que **se corrigió en el código**, lo que **se documentó como limitación** porque no puede arreglarse sin reejecutar los notebooks con los datos, y lo que queda como **trabajo futuro**. Los notebooks entregados no se modificaron salvo por una nota metodológica en markdown; sus salidas son las de la ejecución original.

## 1. Correcciones aplicadas

| Hallazgo | Corrección |
|---|---|
| El informe, la guía del video y las figuras citados en el README no estaban en el repositorio | Informe IEEE en `reports/final/informe.tex` (PDF compilado), guion en `reports/final/guion_video.md`, figuras vectoriales en `reports/figures/` generadas desde las salidas de los notebooks (`scripts/make_report_figures.py`) |
| README con datos inexactos (30 a 50 imágenes propias; dos modelos de ML "mínimo") y diagrama de carpetas desactualizado | README reescrito con las cifras reales, organización por fases y pasos de reproducción |
| Comentarios de `config.py` decían que Estándar provenía de Mixed | Corregidos: Estándar proviene de las carpetas Regular; Mixed solo enriquece train |
| Sin pruebas automáticas (`tests/` vacío) | 23 pruebas con imágenes sintéticas: segmentación, tamaño, casi-duplicados, partición sin fuga, características, métricas, privacidad, inferencia y selección (`python -m pytest`) |
| `grouped_split` fallaba con pandas recientes (arreglo de solo lectura) | `to_numpy(copy=True)` |
| La aplicación no tenía umbral de confianza ni aviso de uso, y no medía el tiempo | `src/app/inference.py`: abstención "No seguro" por debajo de 0,60 (ajustable), aviso de apoyo, tiempo de análisis; la lógica es probable sin Streamlit |
| Sin medidas de privacidad sobre fotos propias | `src/data/privacy.py` elimina EXIF (incluido GPS) y audita el resultado; con pruebas |
| Sin métricas orientadas al costo ni prueba de significancia | `src/models/metrics.py`: matriz de costos, MAE ordinal, McNemar exacto, bootstrap |
| Selección de variantes y modelo con el conjunto de **prueba** (ablation con/sin Mixed y "mejor modelo" en el notebook 5) | `src/models/selection.py` elige por F1-macro de **validación** y usa validación cruzada **agrupada** (`StratifiedGroupKFold`); ver limitación 2 |
| Archivos ajenos al proyecto (`notebooks - Shortcut.lnk`, `labels_legacy_backup.csv` de 3 MB) | Eliminados |
| `.gitignore` excluía las figuras del informe y tenía una entrada incompleta | Figuras versionadas; entrada corregida |
| Sin licencia aunque el README la mencionaba | `LICENSE` (MIT) |

## 2. Limitaciones que requieren reejecutar con los datos

1. **Segmentación con fondo claro.** Con imágenes sintéticas (fruta saturada sobre fondo gris claro uniforme), `segment_fruit` por defecto une las máscaras de Otsu de saturación y de gris; la de gris cubre el fondo y el resultado es la imagen completa, así que se devuelve el respaldo de "imagen completa" (`fallback=True`, diámetro normalizado 0,707). La prueba `test_legacy_mode_falls_back_on_light_background` lo documenta. No se sabe con qué frecuencia ocurre en el dataset real. Se añadió `segment_fruit(..., fix_polarity=True)`, que invierte cada máscara si ocupa el borde de la imagen (probada con fondos claros y oscuros). **No es el valor por defecto** porque los manifests, los umbrales de tamaño (`q33 = 0,245`, `q66 = 0,372`) y los resultados reportados se generaron con el comportamiento original. Para adoptarlo: activar la opción, repetir la fase 3 y recalcular los umbrales.
2. **Variante elegida con el test.** En la ejecución original, "con o sin Mixed" se eligió comparando F1 en test (`ml_models.ipynb`, `cnn.ipynb`). En ML la ganadora fue "sin Mixed" para ambos modelos; la diferencia es pequeña (XGBoost 0,905 frente a 0,891) y la selección por validación probablemente coincida, pero no se verificó. Las cifras de test de los tres modelos son las de la ejecución original. El código corregido (`src/models/selection.py`) debe usarse en la próxima ejecución.
3. **Validación cruzada no agrupada.** El `GridSearchCV` original usó `cv=5` estratificado sin `groups`: ráfagas de la misma fruta pudieron caer en pliegues de entrenamiento y de validación, y por eso el F1 de CV no se reporta como estimación de generalización. La partición train/val/test sí es agrupada (0 grupos cruzan particiones).
4. **Etiquetas de Mixed.** La heurística de daño por color marca como Descarte al 90 % de una muestra de 300 imágenes de la carpeta Good y solo al 71,6 % de las de Mixed; no es un auditor fiable de Premium. Los 1525 recortes añadidos a train (Descarte 846, Estándar 494, Premium 185) heredan ese sesgo, lo que es coherente con que Mixed empeore a RF (−0,038 F1) y XGBoost (−0,014) y mejore a la CNN (+0,130). Los umbrales de daño no se validaron contra una norma; el nombre "NTC-4580" que aparece en versiones previas de la documentación proviene del equipo y su texto no pudo verificarse.
5. **Fuente y clase confundidas.** En train (sin Mixed) el 83 % de las imágenes de Estándar proviene del conjunto propio (1413 de 1700), mientras que el 86 % de Premium y el 88 % de Descarte vienen de Kaggle. Un modelo podría usar rasgos de la fuente (fondo, cámara) como atajo. El mejor accuracy en el conjunto propio (0,951) frente a Kaggle (0,880) es compatible con ese atajo y no demuestra generalización. Falta una evaluación equilibrada por fuente y clase.
6. **Procedencia del conjunto propio.** El repositorio no registra cuántas fotos tomó cada integrante, el protocolo de captura ni el consentimiento de los vendedores; `labels_own.csv` es solo una plantilla de tres filas de ejemplo. El informe lo reporta como limitación.
7. **Tamaño.** Es la fracción del encuadre que ocupa la fruta, discretizada en terciles; no se validó contra medidas físicas y está asociado a la calidad en test (los Premium aparecen más grandes en el encuadre; χ² de independencia con p < 0,001).
8. **Latencia de la CNN y de Raspberry Pi** no medidas; sí la del preprocesamiento (ver `docs/DESPLIEGUE.md`).

## 3. Trabajo futuro priorizado

1. Reejecutar fases 3 y 4 con `fix_polarity=True`, selección por validación y CV agrupada; comparar contra los resultados actuales.
2. Evaluación equilibrada por fuente × clase y entrenamiento con adaptación de dominio.
3. Etiquetado manual de una muestra de Mixed y de Good para medir el ruido real; reemplazar la heurística de color.
4. Transfer learning (MobileNetV2 o similar) y comparación con la CNN desde cero.
5. Protocolo de captura con referencia de escala (tarjeta o moneda) para un tamaño físico.
6. Calibración de probabilidades antes de fijar el umbral de abstención.

## Segunda revisión: notebooks reescritos

Los notebooks se regeneraron desde `scripts/build_*_nb.py` y se entregan sin ejecutar. Esto reemplaza lo dicho arriba sobre correcciones pendientes de reentrenamiento: el código ya las aplica, pero **sus resultados aún no existen**.

| Pendiente anterior | Qué hace ahora el código |
|---|---|
| Selección con F1 de test | Hiperparámetros por CV agrupada; variante y modelo por validación; test una sola vez |
| Fuente confundida con la clase | Tope por fruta, calidad y fuente; variante con pesos por fuente; entrenar en una fuente y evaluar en la otra |
| Segmentación con fondo claro | Corrección de polaridad activada y tasa de fallo medida |
| Heurística de daño | Medida contra las carpetas y plantilla para anotación humana (pendiente de llenar) |
| Latencia de la CNN | Medida de extremo a extremo |
| Sin intervalos ni pruebas entre modelos | Bootstrap por grupos y McNemar |
| Sin calibración | Temperatura y umbral ajustados en validación, usados por la aplicación |
| Imagen en blanco clasificada como Premium con confianza 1,00 (hallado en la prueba con datos sintéticos) | La aplicación responde "No seguro" si no detecta fruta |

Limitación conocida: una imagen de ruido aleatorio todavía puede clasificarse con alta confianza; no hay un detector de "esto no es una fruta".

Siguen dependiendo del equipo: la anotación humana (`data/annotations/validacion_humana.csv` y `tamano_manual.csv`, que se crean al ejecutar) y el protocolo de captura de las fotos propias.
