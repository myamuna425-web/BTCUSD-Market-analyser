@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
    echo Python launcher "py" was not found. Install Python 3.11 and try again.
    pause
    exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
    py -3.11 -m venv .venv
    if errorlevel 1 goto setup_failed
)
if not exist ".venv\btc-v10-ready" (
    .venv\Scripts\python.exe -m pip install -r requirements-launch.txt
    if errorlevel 1 goto setup_failed
    type nul > ".venv\btc-v10-ready"
)
set "PYTHONPATH=%CD%\07_BTCUSD_Research_App;%CD%\10_ML_DL_Integration;%CD%\11_OCR_Development;%PYTHONPATH%"
echo Starting approved BTCUSD V10 OCR candidate...
.venv\Scripts\python.exe -m streamlit run btcusd_research_app_v10_ocr_candidate.py
exit /b %errorlevel%
:setup_failed
echo Setup failed. Check Python 3.11 and internet access, then run launch.bat again.
pause
exit /b 1
