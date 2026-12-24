# Guion del video (máximo 10 minutos)

Cada integrante presenta una parte distinta del sistema y responde por el conjunto en la sustentación. Orden y tiempo sugeridos:

| Min | Tema | Contenido | Evidencia en pantalla |
|---|---|---|---|
| 0:00 a 1:00 | Problema y objetivo | Pérdidas en la clasificación manual, tres clases de calidad y tres de tamaño, criterios de éxito de la fase 1 | `reports/final/informe.pdf`, tabla de criterios |
| 1:00 a 3:00 | Datos y EDA | FruitNet y conjunto propio, desbalance (IR = 2,08; granada = 49,6 % de Premium), domain shift, casi-duplicados | `EDA.ipynb`, figuras de clases y brillo |
| 3:00 a 4:30 | Preparación | Cap por fruta × clase, partición agrupada, segmentación y tamaño, tratamiento de Mixed y límites de su etiquetado | `preprocessing.ipynb`, tabla de composición |
| 4:30 a 6:00 | Modelado | HOG + color, RF y XGBoost con rejilla, CNN desde cero, ablation con y sin Mixed | `ml_models.ipynb`, `cnn.ipynb` |
| 6:00 a 7:30 | Evaluación | Tabla comparativa, matriz de confusión, errores por clase adyacente, desglose por fuente, intervalo de confianza | `model_evaluation.ipynb`, `fig_modelos.pdf` |
| 7:30 a 8:30 | Aplicación | Demo en vivo: imagen clara, imagen difícil con "No seguro", tiempo de análisis | `streamlit run src/app/app.py` |
| 8:30 a 9:30 | Ética y limitaciones | Falso aceptado, privacidad, sesgo de fuente, limitaciones de la auditoría | `docs/ETICA_E_IMPACTOS.md`, `docs/AUDITORIA_Y_CORRECCIONES.md` |
| 9:30 a 10:00 | Cierre | Conclusiones y trabajo futuro | informe, sección final |

Reglas: mostrar el repositorio ejecutándose (no solo diapositivas), mencionar cada limitación que figura en el informe y no afirmar nada que no esté en las salidas de los notebooks.
