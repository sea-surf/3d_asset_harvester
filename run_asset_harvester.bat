@echo off
setlocal
cd /d "%~dp0"
echo ============================================================
echo   3DGS ^& Mesh Asset Harvester Studio
echo   Launching at http://127.0.0.1:8085 ...
echo ============================================================

where uv >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    uv run --with numpy --with scipy --with opencv-python --with ultralytics --with "clip @ git+https://github.com/ultralytics/CLIP.git" python -m app.server --port 8085 --open
    goto :eof
)

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m app.server --port 8085 --open
    goto :eof
)

echo [Info] 'uv' or '.venv' not found; running with system Python...
python -m app.server --port 8085 --open
pause
