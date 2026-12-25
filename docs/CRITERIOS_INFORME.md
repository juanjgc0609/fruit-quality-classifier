# Lista de verificación del informe frente a la rúbrica

Las 37 subtareas del informe. "Qué exige el 5,0" resume el descriptor más alto y lo que
suele faltar para alcanzarlo. **Listo** significa que el contenido o el código existe;
**Con datos** significa que falta la cifra, que sale de `reports/figures/report_numbers.json`
al ejecutar `scripts/run_all.py`; **Persona** significa que lo debe aportar el equipo.

| Id | Qué exige el 5,0 | Dónde sale | Estado |
|---|---|---|---|
| 1.I1 | Privacidad, consentimiento, sesgo y uso responsable desarrollados en el texto, no solo en una tabla | `ETICA_E_IMPACTOS.md` §1 | Listo |
| 1.I2 | Principio citado con número y una frase de por qué aplica a esa situación | `ETICA_E_IMPACTOS.md` §1.1 | Listo |
| 1.I3 | Tabla numerada: situación, principio, medida | `ETICA_E_IMPACTOS.md` §1 | Listo |
| 1.I4 | Medidas aplicadas, con evidencia y conectadas con su dilema | `privacy.py`, abstención, `terceros`, rechazo de frutas | Con datos (conteo EXIF) |
| 2.I1 | Privacidad, seguridad y percepción de vigilancia, con positivos y riesgos | `ETICA_E_IMPACTOS.md` §2 | Listo |
| 2.I2 | Costos del sistema frente a beneficios, con argumentos | Notebook 5 §4.4 y §5.2 (trabajo que ahorra) | Con datos |
| 2.I3 | Energía de entrenamiento e inferencia y hardware requerido | Notebooks 4 y 5 §10 | Con datos |
| 2.I4 | Otros contextos culturales y regulatorios | `ETICA_E_IMPACTOS.md` §2 | Listo |
| 2.I5 | Matriz con positivos, riesgos y mitigación justificada | `ETICA_E_IMPACTOS.md` §2 | Listo |
| 2.I6 | Análisis inicial y final en el informe, y conclusión explícita de viabilidad | `ETICA_E_IMPACTOS.md` §4; notebook 5 §5.2 y §11 | Con datos |
| 3.I1 | Criterio operacional de cada clase y cómo se mapeó cada carpeta, incluida Mixed | `GUIA_ANOTACION.md`, `data/README.md` | Listo |
| 3.I2 | f: X → Δ³, riesgo empírico, pérdida, tamaño y flujo formal | Notebook CNN §1 y §2, `isolate.py` | Listo |
| 3.I3 | Cada razón de complejidad unida a la decisión que motivó | `DECISIONES.md` | Listo |
| 3.I4 | Objetivos con metas y por qué esa métrica refleja el costo del error | `config.TARGETS`; notebook 5 §4 | Listo |
| 4.I1 | Fases con evidencia y diagrama propio con iteraciones | Notebook 1 | Listo |
| 4.I2 | Número, origen, condiciones de captura, criterios y reparto por fruta y clase de las fotos propias | Notebook 3; `data/README.md` | Persona |
| 4.I3 | Distribución, calidad y variabilidad con cifras, y qué decisión produjo cada hallazgo | Notebook 2 | Con datos |
| 4.I4 | Justificación de cada modelo y de los descartados, incluido por qué sí o no *transfer learning* | Notebooks 4 | Con datos |
| 4.I5 | Cuántas imágenes se descartaron, agruparon o corrigieron | `excluded.csv`, `data/clean/report.csv` | Con datos |
| 4.I6 | Carga y cámara, flujo, tecnología justificada, tiempos y limitaciones | `DESPLIEGUE.md` | Listo |
| 5.I1 | Efecto de cada operación, incluido el del tamaño de entrada sobre defectos pequeños | `isolate.py`; notebook CNN §1 | Listo |
| 5.I2 | Fundamento de las características y umbrales de tamaño justificados | `handcrafted.py`; notebook 3 | Listo |
| 5.I3 | Pérdida, optimizador, regularización, convolución, Gini, objetivo de XGBoost | Notebooks 4 | Listo |
| 5.I4 | Tamaños, estratificación, grupos y **rangos** de búsqueda | Notebooks 3 y 4 | Con datos |
| 5.I5 | Ecuaciones de precisión, recall, F1, kappa y costo; métrica principal justificada | `metrics.py` | Listo |
| 6.I1 | Todos los modelos en el mismo test, con línea base trivial | Notebook 5 §2 | Con datos |
| 6.I2 | Brecha cuantificada y efecto medido de cada control | Notebook 5 §6; notebook CNN §3.2 | Con datos |
| 6.I3 | Por clase, fuente y fruta, con fotos propias aparte y causas | Notebook 5 §7 | Con datos |
| 6.I4 | Ejemplos visuales, causas y evaluación del tamaño | Notebook 5 §8 y §9 | Con datos y persona |
| 6.I5 | Cifras de trabajos con el mismo dataset y diferencia de protocolo | Notebook 5 §12 | Con datos |
| 7.I1 | Conclusiones con la cifra de fotos externas, no solo la global | Notebook 5 §14 | Con datos |
| 7.I2 | Mejoras ligadas a una debilidad medida | Notebook 5 §14 | Con datos |
| 8.I1 | Máximo 7 páginas; formulación, ética e impactos en secciones propias | `informe.tex` | Con datos |
| 8.I2 | Carta, dos columnas, autores con departamento, ciudad, país y **correo**, ecuaciones numeradas | `informe.tex` | Con datos |
| 8.I3 | Figuras vectoriales legibles y diagrama de arquitectura | `informe.tex` | Con datos |
| 8.I4 | Redacción clara y referencias IEEE leídas y citadas | `informe.tex` | Con datos |
| 8.I5 | Enlace, organización por fases y cómo entrenar y ejecutar la aplicación | `README.md` | Listo |

## Lo que se añadió y no es habitual en estos proyectos

| Aporte | Problema que resuelve | Dónde |
|---|---|---|
| Fruta aislada, con la mano retirada | Fondo y mano como pista de la calidad | `src/data/isolate.py` |
| Salida ordinal con unimodalidad demostrada | «Premium 60 %, Descarte 30 %» no tiene sentido | `src/models/ordinal.py` |
| Clase "otra" para rechazar frutas ajenas | Un limón clasificado como lima, con una calidad inventada | `src/models/fruit_id.py` |
| Aviso de variedades sin ejemplos dañados | En FruitNet no hay manzanas verdes malas: «verde = Premium» | `src/models/support.py` |
| Umbral con error máximo certificado | «Si una persona verifica todo, ¿para qué sirve?» | `src/models/selective.py` |
| Comparación del modelo con dos personas | Afirmar que es mejor o peor que una persona sin medirlo | Notebook 5 §5.3 |
| Sensibilidad a la matriz de costos | Costos supuestos sin analizar | Notebook 5 §4.4 |
