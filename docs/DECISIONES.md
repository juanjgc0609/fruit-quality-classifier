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

## Alternativas no implementadas

| Alternativa | Razón |
|---|---|
| Segmentación con redes (U2-Net) o detector (YOLO) | Dependencia pesada; el fondo de los datos es simple. Revisar si la segmentación falla en fotos reales |
| Red multitarea o un modelo por fruta | Divide los datos; la fruta se reconoce con un modelo aparte |
| Ajuste fino de una red preentrenada | El alcance es un modelo propio; la red congelada queda como referencia |
| Video en vivo | No cambia la evaluación del modelo |
| Corrección de perspectiva o marcador de referencia automático | Requiere un montaje de captura que no existe en los datos |
