@echo off
if exist ".venv\Scripts\python.exe" (
    set PY=.venv\Scripts\python.exe
) else (
    set PY=python
)
%PY% -m pip install -r requirements.txt -r requirements-analysis.txt
