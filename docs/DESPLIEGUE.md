# Despliegue (fase 6)

## Arquitectura

```
Imagen (archivo o cámara) -> RGB en memoria
   |-> segmentación Otsu + morfología (src/data/segmentation.py) -> diámetro normalizado -> tamaño (umbrales del train)
   |-> modelo de calidad:  XGBoost (HOG + color HSV)  o  red neuronal elegida en validación
        -> probabilidades por clase -> si max p < umbral: "No seguro"
   -> interfaz Streamlit: caja de la fruta, calidad, confianza, tamaño, tiempo de análisis
```

La lógica vive en `src/app/inference.py` (sin Streamlit, probada con `pytest`) y la interfaz en `src/app/app.py`.

## Ejecución

```bash
streamlit run src/app/app.py
```
Requiere `models/saved/best_quality_ml.pkl`, `data/processed/size_thresholds.json` y, opcionalmente, `models/saved/cnn_quality.keras` (se generan en las fases 3 y 4).

## Funcionamiento

- **Entrada:** subir imagen (jpg, png y, con `pillow-heif`, HEIC) o tomar una foto con la cámara web.
- **Salida:** calidad (Premium, Estándar, Descarte o *No seguro*), confianza, tamaño y probabilidades por clase.
- **Umbral de confianza:** 0,60 por defecto (`LOW_CONFIDENCE_THRESHOLD`), ajustable en la barra lateral.
- **Privacidad:** la imagen se procesa en memoria; la aplicación no guarda imágenes.

- **Fruta:** reconocida o elegida por el usuario; define los terciles de tamaño.
- **Revisión:** se pide también si los dos modelos discrepan o la fruta no se reconoce.
- **Correcciones:** el operario puede registrar la clase correcta en
  `data/annotations/correcciones.csv`, sin guardar la imagen.
- **Lotes:** `python scripts/predict.py CARPETA --out resultados.csv`.

El rechazo de frutas desconocidas se basa en la confianza de un clasificador y puede no
detectar objetos ajenos; mídalo con `data/external_unknown/` antes de confiar en él.

## Latencia

Medida con `scripts/benchmark_inference.py` en un contenedor con CPU Xeon a 2,1 GHz (1 hilo), imágenes de 640×480: segmentación 4,5 ms y extracción de características 2,8 ms (medianas). Un XGBoost sustituto con los mismos hiperparámetros (400 árboles, profundidad 6, 1860 entradas) entrenado con datos aleatorios predice en ≈ 0,4 ms por imagen; es una cota de orden de magnitud, no la medición del modelo guardado. La latencia de la CNN no se midió. Todo queda muy por debajo del umbral de 500 ms definido en la fase 1; en Raspberry Pi 4B no se midió.

## Limitaciones

- El tamaño es la **fracción del encuadre** que ocupa la fruta (diámetro equivalente / diagonal), no un diámetro físico: no hay referencia de escala.
- Los umbrales de tamaño son terciles del train, así que las tres clases quedan balanceadas por construcción.
- Con fondo claro y uniforme la segmentación por defecto puede devolver la imagen completa (hay una opción corregida; ver `docs/AUDITORIA_Y_CORRECCIONES.md`).
- La separación de varias frutas usa umbralización y *watershed*; solo se ha probado con imágenes sintéticas y falla con fondos con textura.
- Entrenado con FruitNet (seis especies) y un conjunto propio; no generaliza a otras especies ni variedades.
