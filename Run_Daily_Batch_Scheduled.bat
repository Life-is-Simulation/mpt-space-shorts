@echo off
setlocal
cd /d "%~dp0"

if not exist "storage\daily_batches" mkdir "storage\daily_batches"
if not exist "state" mkdir "state"
if not exist "models" mkdir "models"
if not exist "assets\sfx" mkdir "assets\sfx"

set "LOG_DIR=storage\daily_batches"
for /f "usebackq tokens=1,* delims==" %%A in (".env") do (
    if /I "%%~A"=="YT_DUMP_DIR" if not "%%~B"=="" set "LOG_DIR=%%~B"
)
if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"

set "COMPOSE_FILES=-f docker-compose.yml"
nvidia-smi >nul 2>&1
if not errorlevel 1 if exist "docker-compose.gpu.yml" (
    set "COMPOSE_FILES=-f docker-compose.yml -f docker-compose.gpu.yml"
)

echo [%date% %time%] Starting scheduled Space Shorts catch-up batch... >> "%LOG_DIR%\batch_runner.log"
docker compose %COMPOSE_FILES% run --rm --service-ports batch-runner python batch_runner.py --catchup >> "%LOG_DIR%\batch_runner.log" 2>&1
echo [%date% %time%] Finished with exit code %errorlevel%. >> "%LOG_DIR%\batch_runner.log"
exit /b %errorlevel%
