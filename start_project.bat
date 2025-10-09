@echo off
echo Starting Skill-Salary Correlation Study Project...
echo.

REM Activate virtual environment
call .venv\Scripts\activate

echo Virtual environment activated!
echo.
echo Available commands:
echo   1. python dashboard/app.py          - Start the Dash dashboard
echo   2. jupyter lab                      - Start JupyterLab
echo   3. jupyter notebook                 - Start Jupyter Notebook
echo.
echo To run the dashboard: python dashboard/app.py
echo To run Jupyter: jupyter lab
echo.

cmd /k