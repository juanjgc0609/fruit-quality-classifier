# Ética e impactos de FruitVision

Marco de referencia: *ACM Code of Ethics and Professional Conduct* (2018), principios 1.1 (bienestar), 1.2 (evitar el daño), 1.3 (honestidad), 1.4 (equidad), 1.5 (respeto por el trabajo ajeno), 1.6 (privacidad) y 2.5 (evaluación completa de sistemas y riesgos); y la Ley 1581 de 2012 de Colombia (protección de datos personales). Cada medida indica su **estado**: *aplicada* (hay evidencia en el repositorio), *implementada* (código y pruebas disponibles, pendiente de ejecutarse sobre los datos reales) o *protocolo* (norma de trabajo para futuras capturas, sin evidencia de ejecución).

> Las cifras de este documento son de la ejecución anterior. Actualícelas con
> `reports/figures/report_numbers.json` tras ejecutar el pipeline sobre los datos reales.

## 1. Decisiones éticas

| Situación | Principio | Medida | Estado y evidencia |
|---|---|---|---|
| Falso aceptado: un Descarte clasificado como Premium llega al consumidor | ACM 1.2, 2.5 | Se mide el recall de Descarte (0,935) y la tasa de Descarte aceptado como Premium (10 de 353); matriz de costos que penaliza ese error 10 veces más que el inverso; la aplicación se abstiene bajo el umbral de confianza y muestra aviso de apoyo | Aplicada: `notebooks/5_evaluation`, `src/models/metrics.py`, `src/app/inference.py`, pruebas en `tests/` |
| Sesgo por especie: Pomegranate_Good es el 49,6 % de Premium | ACM 1.4 | Tope de 400 imágenes por fruta × clase y `class_weight='balanced'` | Aplicada: `notebooks/3_data_preparation` (Pomegranate baja a 16,7 % de Premium) |
| Sesgo de dominio: dataset de otro país frente a fotos locales | ACM 1.4, 1.3 | Evaluación separada por fuente y pruebas de Mann-Whitney sobre brillo, contraste y saturación | Aplicada: `notebooks/2_data_understanding` (sección 8) y `5_evaluation` (sección 6) |
| Etiquetas subjetivas de calidad | ACM 1.3 | Criterios escritos por clase, auditoría de ruido de etiqueta e informe de sus límites (la heurística de daño marca como Descarte al 90 % de una muestra de Good) | Aplicada: `data/README.md`, `notebooks/3_data_preparation` (sección 5) |
| Datos de terceros: dataset de Kaggle con estructura FruitNet (Meshram y Patil, 2022) | ACM 1.5 | Cita del dataset y de las librerías; el dataset no se redistribuye | Aplicada: `README.md`, `data/README.md`, informe |
| Metadatos EXIF con ubicación en fotos propias | ACM 1.6; Ley 1581 | Se regraba solo el contenido de píxeles y se audita que no quede GPS | Implementada: `src/data/privacy.py` con pruebas; falta ejecutarla sobre `data/raw` y registrar el conteo |
| Personas o puestos identificables en fotos propias, consentimiento | ACM 1.6; Ley 1581 | Fotografiar una fruta aislada sobre fondo simple, pedir permiso verbal al vendedor, descartar fotos con personas | Protocolo (sin registro de consentimientos en el repositorio) |
| Privacidad de quien use la aplicación | ACM 1.6 | La imagen se procesa en memoria y no se guarda ni se envía a terceros; solo se registran las correcciones (sin imagen) | Aplicada: `src/app/app.py` (`log_correction`) |
| Opacidad del modelo | ACM 1.3 | La aplicación muestra probabilidades por clase y la caja de la fruta detectada; Grad-CAM queda como mejora | Aplicada (probabilidades) / trabajo futuro (Grad-CAM) |

### 1.1 Por qué aplica cada principio

- **Evitar el daño (ACM 1.2) y evaluar riesgos (2.5).** Quien compra no puede ver el error
  del modelo; quien lo despliega sí puede medirlo. Por eso se informa la cota superior de
  Descartes aceptados y no solo la exactitud.
- **Honestidad (1.3).** Un sistema que siempre responde aparenta saber más de lo que sabe.
  Si la fruta no es una de las seis conocidas, la aplicación dice que no la reconoce y no
  informa calidad.
- **Equidad (1.4).** Un error concentrado en una fruta o una región perjudica a quien
  produce esa fruta. Se informa el desempeño por fruta y por fuente, no solo el promedio.
- **Trabajo ajeno (1.5).** El conjunto propio se reunió entre todo el curso y contiene
  imágenes de conjuntos públicos. Se separan por origen y se citan; llamarlas propias sería
  falso.
- **Privacidad (1.6, Ley 1581 de 2012).** Una foto de una fruta en la mano puede llevar
  ubicación en sus metadatos y rasgos de una persona. El aislamiento elimina la mano y el
  fondo de las imágenes con que se entrena, y `privacy.py` elimina los metadatos.

## 2. Matriz de impactos y mitigaciones

| Dimensión | Impacto positivo | Riesgo | Mitigación | Evidencia o supuesto |
|---|---|---|---|---|
| Social | Criterio uniforme entre puestos; menos disputas por la calidad | Percepción de vigilancia con una cámara fija; desplazamiento de clasificadores manuales; confianza excesiva | Cámara solo sobre la mesa de clasificación con aviso visible; el sistema asiste al operario y se abstiene si duda; capacitar en lugar de reemplazar | Supuesto de diseño; la abstención está implementada |
| Económico | Menos pérdidas por mala clasificación, estandarización, velocidad (preprocesamiento ≈ 8 ms por imagen) | Costo de cámara, equipo y etiquetado local; el costo de un falso aceptado supera al de un falso rechazado | Hardware común (laptop o equivalente); recalibrar la matriz de costos con precios reales; XGBoost y RF no requieren GPU | Matriz de costos ilustrativa (`src/config.py`); con ella XGBoost tiene un costo medio de 0,26 por imagen |
| Ambiental | Menos desperdicio si se enruta cada fruta a su canal | Energía de entrenamiento e inferencia | Modelos clásicos livianos; sin GPU; reutilizar modelos guardados | Entrenamiento completo en CPU ≈ 1,5 h (≈ 0,07 a 0,15 kWh para 45 a 100 W, supuesto de potencia) |
| Global y regulatorio | Aplicable a otras cadenas con reentrenamiento local | Variedades y criterios de calidad locales distintos de FruitNet; datos personales (Ley 1581 de 2012, RGPD en otros países); normas de calidad comercial (NTC, Codex) | Reentrenar o ajustar con fotos locales; auditar sesgo por fuente antes de desplegar; no almacenar imágenes | La brecha entre fuentes está medida; el ajuste local es trabajo futuro |

## 3. Análisis final de impactos a la luz de los resultados

- **Viabilidad técnica.** XGBoost supera los umbrales definidos en la fase 1 (accuracy ≥ 0,88, F1-macro ≥ 0,85, recall de Descarte ≥ 0,92, latencia < 500 ms).
- **Riesgo residual.** 23 de 353 Descartes (6,5 %) se clasifican como una clase mejor, y 10 de ellos como Premium. Con 1076 imágenes de prueba el intervalo de confianza del accuracy es de aproximadamente ±1,8 puntos, así que no hay base para afirmar mejoría frente a RF o la CNN.
- **Decisión.** El sistema es apto como apoyo con revisión humana de los "No seguro" y de todo Descarte. No es apto como inspector sanitario autónomo ni para generalizar a otras variedades sin reentrenar.

## 4. Matriz antes y después de los resultados

La columna «medido» se completa tras la ejecución sobre los datos reales.

| Riesgo previsto | Mitigación | Métrica que lo vigila | Medido |
|---|---|---|---|
| Descarte vendido como apto | Abstención, aviso por mínimo costo, revisión si los modelos discrepan | Descartes aceptados, con intervalo de Wilson | Pendiente |
| El modelo aprende la fuente o el fondo | Topes por fuente y controles de atajo | Leave-one-source-out, AUC de fuente, F1 de los controles | Pendiente |
| Peor desempeño en alguna fruta | Reporte por fruta | Exactitud y errores por fruta | Pendiente |
| Falla con fotos locales | Prueba externa y registro de correcciones | Brecha de F1 entre test y externa | Pendiente |
| Consumo de energía | Modelos livianos en CPU | kWh estimados | Pendiente |

## 5. Marco profesional

- Ley 842 de 2003 (Código de Ética Profesional de la Ingeniería, Colombia): el ingeniero
  responde por la veracidad de lo que certifica; el sistema no certifica inocuidad.
- ODS 12, meta 12.3: reducir pérdidas de alimentos. Es un objetivo al que la herramienta
  puede contribuir; no se ha medido ninguna reducción.

## 6. Declaración de uso de herramientas de IA

En la revisión de este repositorio se usó Claude (Anthropic) para reescribir código,
notebooks, pruebas y documentación. Las decisiones y los resultados deben ser
verificados y asumidos por los autores.
