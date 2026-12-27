@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "CONDA="
for %%D in ("%USERPROFILE%\miniconda3" "%USERPROFILE%\anaconda3" "%LOCALAPPDATA%\miniconda3" "%ProgramData%\miniconda3" "%ProgramData%\anaconda3") do if not defined CONDA if exist "%%~D\condabin\conda.bat" set "CONDA=%%~D\condabin\conda.bat"
if not defined CONDA (
  echo No se encontro conda.
  pause
  exit /b 1
)
call "%CONDA%" activate fruit-quality
if errorlevel 1 (
  echo Falta el entorno fruit-quality: conda env create -f environment.yml
  pause
  exit /b 1
)
python scripts\run_all.py --clean %*
echo.
echo El registro queda en reports\run.log
pause
