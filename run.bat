@echo off
REM One-click setup + launch for Windows. Needs Python 3.10+ installed (python.org, tick "Add to PATH").
cd /d "%~dp0"
if not exist .venv (
  echo First run: creating environment and installing libraries. This takes a few minutes...
  python -m venv .venv || (echo Python not found. Install it from python.org first. & pause & exit /b 1)
  .venv\Scripts\python -m pip install --upgrade pip
  .venv\Scripts\pip install -r requirements.txt || (echo Install failed. & pause & exit /b 1)
)
.venv\Scripts\streamlit run app.py
pause
