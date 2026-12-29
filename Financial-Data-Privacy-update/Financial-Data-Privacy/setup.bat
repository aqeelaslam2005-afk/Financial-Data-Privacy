@echo off
REM One-command Windows setup: creates .venv with Python 3.12 and installs pinned dependencies.
py -3.12 -m venv .venv || exit /b 1
.venv\Scripts\python -m pip install --upgrade pip || exit /b 1
.venv\Scripts\python -m pip install -r requirements.txt || exit /b 1
echo Setup complete. Activate with: .venv\Scripts\activate
