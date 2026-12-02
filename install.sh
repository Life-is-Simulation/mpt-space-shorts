#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "============================================================"
echo "  Space Shorts Automation Engine - One-Click Installer"
echo "============================================================"

if ! command -v docker >/dev/null 2>&1; then
    echo "[ERROR] Docker is not installed. Install Docker and re-run."
    exit 1
fi

if ! docker info >/dev/null 2>&1; then
    echo "[ERROR] Docker daemon is not running. Start Docker and re-run."
    exit 1
fi

if [ ! -f ".env" ]; then
    cp .env.example .env
    echo "[OK] Created .env from .env.example"
else
    echo "[OK] Existing .env preserved"
fi

mkdir -p storage/daily_batches state models assets/sfx

echo "[1/2] Building hardened Docker image..."
docker compose build

echo "[2/2] Running security and patch verification suite..."
docker compose run --rm --no-deps --entrypoint pytest batch-runner -v tests/test_security_and_patches.py

echo ""
echo "Installation Complete!"
echo "1. Add GROQ_API_KEY (and optional GEMINI/CLOUDFLARE keys) to .env"
echo "2. Run: docker compose run --rm --service-ports batch-runner"
echo "3. Or launch WebUI: docker compose up -d webui (http://127.0.0.1:8501)"
