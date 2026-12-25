# Informe final

- `informe.tex`: informe en formato IEEE (clase `IEEEtran`, dos columnas, papel carta).
- `informe.pdf`: versión compilada.
- Figuras vectoriales en `../figures/` (se regeneran con `python scripts/run_all.py`). **El informe actual describe la ejecución anterior** y debe actualizarse con `report_numbers.json`.

Compilar: `latexmk -pdf informe.tex` (o `pdflatex` dos veces y `bibtex` si se cambia la bibliografía; las referencias están en el propio `.tex`). Requiere TeX Live con `IEEEtran`, `booktabs`, `tikz` y `microtype`.
