@echo off
setlocal
cd /d "%~dp0"

if not exist ".env" (
    copy ".env.example" ".env" >nul
    echo Created .env from .env.example. Set GEMINI_API_KEY and MPT_API_TOKEN in .env before running.
    pause
    exit /b 1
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

docker compose %COMPOSE_FILES% run --rm --service-ports batch-runner
if errorlevel 1 (
    echo.
    echo Batch runner exited with an error. Check logs above.
    pause
    exit /b 1
)

echo.
echo Batch finished! Check outputs inside "%~dp0storage\daily_batches".
pause
