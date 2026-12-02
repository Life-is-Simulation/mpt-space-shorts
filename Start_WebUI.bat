@echo off
setlocal
cd /d "%~dp0"

if not exist ".env" (
    copy ".env.example" ".env" >nul
)

if not exist "storage" mkdir "storage"
if not exist "state" mkdir "state"
if not exist "models" mkdir "models"
if not exist "assets\sfx" mkdir "assets\sfx"

echo Starting hardened MoneyPrinterTurbo WebUI on http://127.0.0.1:8501 ...
docker compose up --build webui
pause
