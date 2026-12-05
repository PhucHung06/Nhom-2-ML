@echo off
setlocal
chcp 65001 >nul

set "PROJECT_ROOT=%~dp0"
set "SRC_DIR=%PROJECT_ROOT%Source code"

set "STREAMLIT_EXE="
if exist "D:\ML\.venv\Scripts\streamlit.exe" (
    set "STREAMLIT_EXE=D:\ML\.venv\Scripts\streamlit.exe"
) else if exist "%PROJECT_ROOT%.venv\Scripts\streamlit.exe" (
    set "STREAMLIT_EXE=%PROJECT_ROOT%.venv\Scripts\streamlit.exe"
) else (
    where streamlit >nul 2>&1
    if %errorlevel%==0 (
        set "STREAMLIT_EXE=streamlit"
    )
)

if "%STREAMLIT_EXE%"=="" (
    echo [LOI] Khong tim thay streamlit.exe trong D:\ML\.venv, .venv cuc bo hoac PATH.
    pause
    exit /b 1
)

set "PYTHONPATH=%SRC_DIR%"
cd /d "%SRC_DIR%"

echo Dang khoi chay PPE Detection Demo...
echo Moi truong: %STREAMLIT_EXE%
"%STREAMLIT_EXE%" run app.py

if %errorlevel% neq 0 (
    echo.
    echo [LOI] Ung dung dung voi ma loi %errorlevel%.
    pause
)
