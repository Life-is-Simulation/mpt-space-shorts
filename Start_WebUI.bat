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

set "COMPOSE_FILES=-f docker-compose.yml"
nvidia-smi >nul 2>&1
if not errorlevel 1 if exist "docker-compose.gpu.yml" (
    set "COMPOSE_FILES=-f docker-compose.yml -f docker-compose.gpu.yml"
)

echo Starting hardened MoneyPrinterTurbo WebUI on http://127.0.0.1:8501 ...
docker compose %COMPOSE_FILES% up --build webui
pause
