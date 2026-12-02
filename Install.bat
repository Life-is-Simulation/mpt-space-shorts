@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ============================================================
echo   Space Shorts Automation Engine - One-Click Installer
echo ============================================================
echo.

where docker >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Docker Desktop is not installed or not on PATH.
    echo Install Docker Desktop from https://www.docker.com/products/docker-desktop/ and re-run.
    pause
    exit /b 1
)

docker info >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Docker Desktop is not running. Start Docker Desktop and re-run.
    pause
    exit /b 1
)

if not exist ".env" (
    copy ".env.example" ".env" >nul
    echo [OK] Created .env from .env.example
) else (
    echo [OK] Existing .env preserved
)

if not exist "storage\daily_batches" mkdir "storage\daily_batches"
if not exist "state" mkdir "state"
if not exist "models" mkdir "models"
if not exist "assets\sfx" mkdir "assets\sfx"

set "COMPOSE_FILES=-f docker-compose.yml"
nvidia-smi >nul 2>&1
if not errorlevel 1 if exist "docker-compose.gpu.yml" (
    set "COMPOSE_FILES=-f docker-compose.yml -f docker-compose.gpu.yml"
    echo [OK] NVIDIA GPU detected - building CUDA + NVENC image
)

echo.
echo [1/2] Building hardened Docker image (this may take a few minutes on first run)...
docker compose build batch-runner
if errorlevel 1 (
    echo [ERROR] Docker base image build failed.
    pause
    exit /b 1
)
if not "%COMPOSE_FILES%"=="-f docker-compose.yml" (
    docker compose %COMPOSE_FILES% build
    if errorlevel 1 (
        echo [ERROR] Docker GPU build failed.
        pause
        exit /b 1
    )
)

echo.
echo [2/2] Running security and patch verification suite...
docker compose %COMPOSE_FILES% run --rm --no-deps --entrypoint pytest batch-runner -v -o cache_dir=/tmp/pytest_cache tests/test_security_and_patches.py
if errorlevel 1 (
    echo [WARN] Some tests failed. Review output above.
)

echo.
echo ============================================================
echo   Installation Complete!
echo   1. Add your GROQ_API_KEY (and optional GEMINI/CLOUDFLARE keys) in .env
echo   2. Double-click Run_Daily_Batch.bat to generate 5 Shorts
echo   3. Double-click Start_WebUI.bat for the browser UI (http://127.0.0.1:8501)
echo ============================================================
pause
