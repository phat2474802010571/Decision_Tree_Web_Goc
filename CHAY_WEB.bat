
@echo off
cd /d "%~dp0"
title Decision Tree Optimization

echo =====================================
echo       DECISION TREE OPTIMIZATION
echo =====================================

python -m pip install -r requirements.txt

if errorlevel 1 (
    echo Loi cai dat thu vien!
    pause
    exit /b 1
)

echo.
echo Dang khoi dong website...

start "" http://127.0.0.1:5000

python app.py

pause
