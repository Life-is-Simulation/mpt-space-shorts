#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [[ ! -f ".env" ]]; then
  cp ".env.example" ".env"
  echo "Created .env from .env.example. Set GEMINI_API_KEY and MPT_API_TOKEN in .env before running."
  exit 1
fi

mkdir -p storage state models assets/sfx

docker compose run --rm --service-ports batch-runner
