@echo off
title Churn Radar - Customer Churn Prediction System
color 0A
cd /d "%~dp0"

REM --- Force UTF-8 console + disable pip's fancy progress bar.
REM     Prevents "UnicodeEncodeError: 'charmap' codec can't encode..." crashes
REM     on Windows terminals that default to cp1252.
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set PIP_PROGRESS_BAR=off
set PIP_DISABLE_PIP_VERSION_CHECK=1

echo ============================================================
echo   Churn Radar - Customer Churn Prediction System
echo   RISE Internship Project 1
echo ============================================================
echo.

REM --- Check Python is installed ---
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python was not found on this machine.
    echo Please install Python 3.10+ from https://www.python.org/downloads/
    echo and make sure "Add Python to PATH" is checked during install.
    pause
    exit /b 1
)

REM --- Create virtual environment if it does not exist ---
if not exist "venv\" (
    echo [1/5] Creating virtual environment...
    python -m venv venv
) else (
    echo [1/5] Virtual environment already exists, skipping creation.
)

call venv\Scripts\activate.bat

echo [2/5] Installing/checking required packages...
python -m pip install --upgrade pip --quiet --progress-bar off
pip install -r requirements.txt --progress-bar off

echo [3/5] Preparing dataset...
if not exist "data\customer_churn.csv" (
    python data\generate_data.py
) else (
    echo Dataset already exists, skipping generation.
)

echo [4/5] Training/loading machine learning model...
if not exist "model\churn_model.pkl" (
    python model\train_model.py
) else (
    echo Trained model already exists, skipping training.
    echo (Delete the "model" folder contents if you want to retrain.)
)

echo [5/5] Launching Churn Radar dashboard...
echo.
echo The app will open at: http://127.0.0.1:5000
echo Press CTRL+C in this window to stop the server.
echo.

start "" http://127.0.0.1:5000
python app.py

pause
