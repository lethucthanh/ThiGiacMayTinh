@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [LOI] Chua tim thay moi truong ao .venv!
    echo Vui long xem huong dan cai dat trong README.md.
    pause
    exit /b 1
)

echo Dang khoi dong Driver Behavior Recognition System...
".venv\Scripts\python.exe" main.py
if errorlevel 1 (
    echo.
    echo [LOI] Chuong trinh ket thuc voi ma loi %errorlevel%.
    pause
)
