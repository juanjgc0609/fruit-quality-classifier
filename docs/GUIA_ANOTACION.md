# Guía de anotación

Protocolo para etiquetar fotos nuevas y para la validación humana. Las etiquetas
del dataset actual son las de sus carpetas de origen; **este criterio no se aplicó
al asignarlas**.

## Calidad

| Clase | Criterio sobre la superficie visible |
|---|---|
| Premium | Área defectuosa de 5 % o menos; sin moho ni podredumbre |
| Estándar | Área defectuosa entre 5 % y 25 %; golpes o manchas localizadas, apta para consumo |
| Descarte | Área defectuosa mayor de 25 %, o cualquier moho, podredumbre o herida abierta |

Reglas: la madurez por sí sola no es un defecto; ante la duda se elige la clase peor;
se anota mirando solo la foto, sin ver la carpeta ni la predicción del modelo.

## Archivos que se llenan a mano

| Archivo (`data/annotations/`) | Columnas a llenar | Mínimo | Lo usa |
|---|---|---|---|
| `validacion_humana.csv` | `humano_1`, `humano_2` (dos personas, por separado) | 30 | Kappa entre anotadores (notebook 3) |
| `tamano_manual.csv` | `tamano_manual` (Pequeño, Mediano, Grande) | 30 | Acuerdo de tamaño (notebook 5) |
| `causas_error.csv` | `causa`: etiqueta, segmentación, daño sutil, fondo o luz, otra | todas | Análisis de errores (notebook 5) |
| `medidas_cm.csv` | `filename`, `objeto`, `diametro_cm` | 10 frutas | Factor a centímetros (notebook 5) |

Las tres primeras plantillas las generan los notebooks. `medidas_cm.csv` se crea a mano:
fotos en `data/raw`, cámara a distancia fija, diámetro medido con regla y el mismo
valor de `objeto` para todas las fotos de una fruta.

## Captura de fotos nuevas

Una fruta por foto, fondo liso, distancia fija, luz difusa, sin personas, con permiso del
vendedor y sin metadatos de ubicación (`src/data/privacy.py`). Para una prueba externa,
usar otra sesión y, si es posible, otro teléfono, y no entrenar con esas fotos.

Fotos de otras frutas u objetos en `data/external_unknown/` permiten medir el rechazo.
