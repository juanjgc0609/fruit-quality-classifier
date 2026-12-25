# Ficha del modelo: FruitVision (XGBoost sobre HOG + color HSV)

| Campo | Contenido |
|---|---|
| Tarea | Clasificar la calidad de **una** fruta por imagen (Premium, Estándar, Descarte) y estimar su tamaño relativo |
| Modelo principal | XGBoost, 400 árboles, profundidad 6, tasa de aprendizaje 0,1; entrada de 1860 dimensiones (HOG 1764 + histogramas HSV de 32 bins por canal 96) |
| Alternativas | Random Forest (400 árboles) y CNN desde cero (≈ 111 mil parámetros, entrada 96×96) |
| Datos | Dataset de Kaggle con estructura FruitNet (Good, Regular, Bad y recortes de Mixed) y un conjunto propio con carpetas Good, Regular y Bad; seis especies: manzana, banano, guayaba, lima, naranja y granada |
| Partición | 70/15/15 por grupos de casi-duplicados (dHash, Hamming ≤ 5), estratificada por clase; test de 1076 imágenes |
| Desempeño (ejecución anterior) | Accuracy 0,905, F1-macro 0,905, recall de Descarte 0,935 (test); línea base 0,328 y 0,165 |
| Uso previsto | Apoyo a la clasificación en puestos de mercado o centros de acopio, con revisión humana |
| Fuera de alcance | Inspección sanitaria autónoma; otras especies; varias frutas por imagen (función de la app sin validar); condiciones de luz muy distintas |
| Riesgos conocidos | Descarte aceptado como Premium (10 de 353); la clase Estándar proviene sobre todo del conjunto propio (83 % de las imágenes de Estándar del train, sin Mixed), así que fuente y clase están confundidas; etiquetas de Mixed asignadas por una heurística de color poco fiable |
| Metadatos de reproducibilidad | Semilla 42; `requirements.txt`; cifras en `reports/figures/report_numbers.json` |
