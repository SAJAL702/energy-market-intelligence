@echo off
cd /d "%~dp0"
set "PY=%TEMP%\sajal-energy-01a27efd\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Run the Windows setup in README.md first.
  pause
  exit /b 1
)
set STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
"%PY%" -m streamlit run app.py --server.address 127.0.0.1
if errorlevel 1 pause
