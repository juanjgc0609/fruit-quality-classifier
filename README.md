# FruitVision: clasificación de calidad y tamaño de frutas

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CRISP-DM](https://img.shields.io/badge/Methodology-CRISP--DM-orange.svg)]()
[![Tests](https://img.shields.io/badge/tests-pytest-informational.svg)](tests/)

Proyecto final de Algoritmos y Programación III (Universidad Icesi, 2026-1). A partir de la foto de una fruta individual, el sistema predice su **calidad** (Premium, Estándar, Descarte) y su **tamaño** (Pequeño, Mediano, Grande), y se abstiene ("No seguro") cuando su confianza es baja.

**Autores:** Juan José Gordillo Córdoba ([@juanjgc0609](https://github.com/juanjgc0609)), Sebastián Jiménez Galvis y Juan Pablo Zambrano Cortez.

## Resultados (conjunto de prueba, n = 1076, sin fuga de casi-duplicados)

| Modelo | Características / arquitectura | Accuracy | F1-macro |
|---|---|---|---|
| Línea base (clase mayoritaria) | n. a. | 0,328 | 0,165 |
| Random Forest | HOG + histograma HSV, GridSearchCV k = 5 | 0,886 | 0,886 |
| **XGBoost** | HOG + histograma HSV, GridSearchCV k = 5 | **0,905** | **0,905** |
| CNN desde cero | 3 bloques Conv-BN-Pool, GAP, Dense, Dropout (≈111 mil parámetros) | 0,886 | 0,886 |

Recall de Descarte con XGBoost: 0,935. Los errores se concentran en clases adyacentes (72 de 102). Por fuente, XGBoost obtiene accuracy 0,880 en imágenes de Kaggle y 0,951 en el conjunto propio, pero esa diferencia no debe leerse como generalización: ver las limitaciones en [`docs/AUDITORIA_Y_CORRECCIONES.md`](docs/AUDITORIA_Y_CORRECCIONES.md). Todas las cifras salen de las salidas guardadas de los notebooks (`reports/figures/report_numbers.json`).

## Dónde está cada cosa (organización por fases de CRISP-DM)

| Fase | Notebook / código | Qué contiene |
|---|---|---|
| 1. Comprensión del negocio | `notebooks/1_business_understanding/` | Problema, objetivos, criterios de éxito, riesgos, diagrama CRISP-DM |
| 2. Comprensión de los datos | `notebooks/2_data_understanding/EDA.ipynb` | Inventario, desbalance, calidad de imagen, pruebas estadísticas, domain shift |
| 3. Preparación | `notebooks/3_data_preparation/preprocessing.ipynb`, `src/data/` | Auditoría de archivos, topes, casi-duplicados y ráfagas, partición agrupada y prueba externa, tamaño por segmentación, recortes de Mixed |
| 4. Modelado | `notebooks/4_modeling/ml_models.ipynb`, `cnn.ipynb`, `src/features/` | Random Forest, XGBoost, CNN, ablation |
| 5. Evaluación | `notebooks/5_evaluation/model_evaluation.ipynb`, `src/models/metrics.py` | Comparación con la línea base, matrices, errores, desglose por fuente |
| 6. Despliegue | `src/app/` ([`docs/DESPLIEGUE.md`](docs/DESPLIEGUE.md)) | Aplicación Streamlit con carga de imagen o cámara y abstención por confianza |

Documentación adicional: [`docs/DECISIONES.md`](docs/DECISIONES.md), [`docs/CRITERIOS_INFORME.md`](docs/CRITERIOS_INFORME.md) (rúbrica, subtarea por subtarea), [`docs/GUIA_ANOTACION.md`](docs/GUIA_ANOTACION.md), [`docs/ETICA_E_IMPACTOS.md`](docs/ETICA_E_IMPACTOS.md) (dilemas, principios, medidas y matriz de impactos), [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md), [`docs/AUDITORIA_Y_CORRECCIONES.md`](docs/AUDITORIA_Y_CORRECCIONES.md) (hallazgos, correcciones y limitaciones conocidas), [`data/README.md`](data/README.md) (datos y criterios de etiquetado).

El informe IEEE está en [`reports/final/`](reports/final/) y el guion del video en [`reports/final/guion_video.md`](reports/final/guion_video.md).

## Cómo reproducir

```bash
git clone https://github.com/juanjgc0609/fruit-quality-classifier.git
cd fruit-quality-classifier
conda env create -f environment.yml && conda activate fruit-quality   # o: pip install -r requirements.txt
pip install -r requirements-dev.txt                                    # pytest
```

1. **Datos.** Descargar el dataset de Kaggle (`ryandpark/fruit-quality-classification`, estructura FruitNet) en `data/external/` y colocar el conjunto propio en `data/raw/` (estructura en [`data/README.md`](data/README.md)). Los datos no se versionan.
   Otros conjuntos públicos (opcional) van en `data/public/<nombre>/`.
2. **Preparar las imágenes** (se reanuda si se interrumpe):
   ```bash
   pip install -r requirements-clean.txt
   python scripts/get_unknown_fruits.py     # frutas ajenas, para aprender a rechazarlas
   python scripts/clean_images.py           # deja solo la fruta: sin mano ni fondo
   ```
   Revisar las hojas de `data/clean/review/` antes de seguir.
   Después, **entrenamiento.** Ejecutar en orden los notebooks de las fases 2 a 5 (`Run All`). La fase 3 genera `data/processed/manifest_*.csv`; la fase 4 guarda los modelos en `models/saved/` (`best_quality_ml.pkl`, `cnn_quality.keras`).
3. **Pruebas automáticas** (no requieren los datos): `python -m pytest -q`.
4. **Aplicación:** `streamlit run src/app/app.py` (requiere los modelos del paso 2).
5. **Clasificar una carpeta:** `python scripts/predict.py CARPETA --out resultados.csv`.
   **Latencia:** `python scripts/benchmark_inference.py --images 200`.
6. **Todo en orden:** doble clic en `ejecutar_todo.bat` (Windows) o `python scripts/run_all.py --clean` aísla la fruta en las imágenes nuevas y ejecuta las fases 2 a 6, guarda las salidas en los notebooks y exporta figuras y cifras a `reports/figures/`.
7. **Informe:** `cd reports/final && latexmk -pdf informe.tex` (ver `reports/final/README.md`).

Semilla global: `SEED = 42` (`src/config.py`). Los notebooks se generan con los scripts de `scripts/build_*_nb.py`.

## Estructura

```
data/annotations/   etiquetas (labels.csv) y plantilla de anotación propia
notebooks/          fases 1 a 6 de CRISP-DM
src/                config, datos (dedup, segmentación, privacidad), características, métricas, selección, app
tests/              pruebas unitarias (pytest) sobre imágenes sintéticas
docs/               ética e impactos, despliegue, ficha del modelo, auditoría
reports/            figuras vectoriales e informe IEEE
scripts/            construcción de notebooks, figuras del informe y benchmark
```

## Uso responsable

El sistema es una **ayuda a la decisión**, no un inspector sanitario: un Descarte clasificado como Premium es el error más costoso y ocurre en el 2,8 % de los Descartes de prueba (10 de 353). La aplicación no almacena imágenes. El detalle está en [`docs/ETICA_E_IMPACTOS.md`](docs/ETICA_E_IMPACTOS.md).

## Referencias

- V. Meshram y K. Patil, "FruitNet: Indian fruits image dataset with quality for machine learning applications," *Data in Brief*, vol. 40, art. 107686, 2022. doi:10.1016/j.dib.2021.107686
- R. Wirth y J. Hipp, "CRISP-DM: Towards a standard process model for data mining," *Proc. PAKDD/PADD*, pp. 29-39, 2000.
- Lista completa en el informe (`reports/final/informe.tex`).

## Estado de las cifras

Los notebooks se entregan **sin ejecutar**: su código cambió (segmentación, tope por fuente, selección por validación, calibración), así que las cifras anteriores ya no describen este pipeline. Las tablas de resultados de este README y `reports/final/informe.pdf` corresponden a la ejecución anterior y deben actualizarse con `reports/figures/report_numbers.json` después de correr `scripts/run_all.py` con los datos reales. Las salidas de la ejecución anterior están en el historial de git (rama `main`).

El código se probó de extremo a extremo con un dataset sintético (`scripts/make_synthetic_dataset.py` y `FRUIT_SMOKE=1`); eso verifica que corre, no su desempeño.
