<div align="center">

# 🌌 Space Shorts Automation Engine (`mpt-space-shorts`)

**A $0/month, security-hardened, YouTube-monetization-compliant daily pipeline that scripts, voices, animates, renders, and schedules 5 faceless Space & Astrophysics Shorts every day.**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Docker Hardened](https://img.shields.io/badge/Docker-Hardened%20UID%201000-2496ED?style=for-the-badge&logo=docker&logoColor=white)](./Dockerfile)
[![Kokoro-82M](https://img.shields.io/badge/TTS-Kokoro--82M%20Apache--2.0-10B981?style=for-the-badge)](https://huggingface.co/hexgrad/Kokoro-82M)
[![stable-diffusion.cpp](https://img.shields.io/badge/Visuals-stable--diffusion.cpp%20%2B%20NASA-7C3AED?style=for-the-badge)](https://github.com/leejet/stable-diffusion.cpp)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B?style=for-the-badge)](./LICENSE)

</div>

---

## ✨ What It Does

Built on top of a security-hardened fork of **MoneyPrinterTurbo `v1.3.11`**, this engine runs an end-to-end daily production workflow:

1. **Fact-Grounded Daily Scripting (4 Real Science + 1 Hard Sci-Fi):**
   - Fetches real astronomical records from **NASA APOD**.
   - Generates 5 unique, non-repetitive Shorts using **Groq** (`openai/gpt-oss-120b` -> `openai/gpt-oss-20b`), with automatic **Gemini Flash** fallback (explicit `GEMINI_USE_VERTEXAI` routing for `AQ.` keys) and optional offline **Ollama** support.
   - Deduplicates topics against `state/topic_history.json` so you never trigger YouTube's Repetitive Content policy.
2. **Monetization-Safe Local Audio & Captions:**
   - Synthesizes narration locally on CPU using **Kokoro-82M** (Apache-2.0 — zero `edge-tts` commercial licensing risk).
   - Generates word-accurate ASS subtitles via **faster-whisper** (`base.en`, `int8`).
3. **Hybrid Visual Engine (`VISUAL_MODE=hybrid`):**
   - Blends real public-domain **NASA Image & Video Library** footage with AI-imagined 9:16 cosmic VFX and 3D anime scenes via **local `stable-diffusion.cpp`** (`.gguf` / `.safetensors` only) and free **Cloudflare Workers AI** (`@cf/black-forest-labs/flux-1-schnell`) animated with Ken Burns zoom & camera shake.
4. **Auto-SEO & Staggered YouTube Shorts Scheduling:**
   - Generates curiosity-gap titles, keyword-rich descriptions with NASA attribution & hashtags, and 12–15 tags.
   - Uploads private scheduled Shorts staggered **4 hours apart** in UTC, automatically sets `containsSyntheticMedia`, and supports `--catchup` to recover missed days without scheduling collisions.

```mermaid
flowchart LR
    A["NASA APOD + Topic History"] --> B["Groq / Gemini Flash (Pydantic JSON)"]
    B --> C["Kokoro-82M TTS + faster-whisper ASS"]
    B --> D["Hybrid Visuals: sd_cpp_local / Cloudflare FLUX + NASA"]
    C --> E["FFmpeg 9:16 Assembly + CC0 SFX"]
    D --> E
    E --> F["Local Dump + Staggered YouTube Uploader"]
```

---

## 🛡️ Security & Hardening Highlights

Every container and service is locked down (see [PATCHES.md](./PATCHES.md) for full details):
- **Non-Root Read-Only Containers:** `appuser` (UID `1000`), `read_only: true`, `cap_drop: [ALL]`, `no-new-privileges:true`, `tmpfs: [/tmp]`, and scoped volumes only.
- **Loopback-Only Ports:** WebUI (`127.0.0.1:8501`), API (`127.0.0.1:8080`), OAuth callback (`127.0.0.1:8081`).
- **Path Traversal & Pickle Prevention:** Canonical `Path.resolve().is_relative_to(...)` guards (`app/utils/file_security.py`), `shell=False` subprocesses, and strict `.gguf` / `.safetensors` allowlisting (hard-rejecting `.ckpt`, `.pt`, `.pth`, `.pkl`).
- **SSRF & Secret Redaction:** Strict HTTPS hostname allowlist (`nasa_provider.py`) and automatic log scrubbing for `GROQ_API_KEY`, `GEMINI_API_KEY`, `CLOUDFLARE_API_TOKEN`, `MPT_API_TOKEN`, and Bearer tokens.

---

## 🚀 One-Click Installation

### Windows
```powershell
git clone https://github.com/Life-is-Simulation/mpt-space-shorts.git
cd mpt-space-shorts
.\Install.bat
```

### Linux / macOS
```bash
git clone https://github.com/Life-is-Simulation/mpt-space-shorts.git
cd mpt-space-shorts
chmod +x install.sh && ./install.sh
```

Then open `.env` and add your free `GROQ_API_KEY` (and optional `GEMINI_API_KEY` / `CLOUDFLARE_API_TOKEN`), and double-click `Run_Daily_Batch.bat` (or `docker compose run --rm --service-ports batch-runner`).
*(Never commit `.env`, `config.toml`, `state/`, or `storage/` — all are ignored in `.gitignore`.)*

### Manual Commands

1. **Dry-run check (no rendering/uploading):**
   ```bash
   docker compose run --rm --no-deps batch-runner python batch_runner.py --dry-run
   ```
2. **Run daily 5-Short batch (with `--catchup` for missed days):**
   ```bash
   docker compose run --rm --service-ports batch-runner python batch_runner.py --catchup
   ```
3. **Run the security & patch test suite:**
   ```bash
   docker compose run --rm --no-deps --entrypoint pytest batch-runner -v tests/test_security_and_patches.py
   ```

---

## ⚠️ Few Problems You Could Face While Getting This to Run

1. **Groq returns `HTTP 403: Access denied. Please check your network settings.`:**
   - **Cause:** Groq's WAF blocks certain VPNs, proxies, or datacenter/regional IPs.
   - **Fix:** Disable your VPN/proxy or switch networks; `batch_runner.py` and `app/services/llm.py` will also automatically fall back to Gemini if configured.
2. **Gemini returns `401 ACCESS_TOKEN_TYPE_UNSUPPORTED`:**
   - **Cause:** Google's newer `AQ.` keys are Vertex AI Express keys, whereas `AIza...` keys are AI Studio keys.
   - **Fix:** Set `GEMINI_USE_VERTEXAI=true` in `.env` for `AQ.` keys, or `false` for `AIza...` keys. Never use deprecated `gemini-2.5-flash` (use `gemini-3.8-flash`).
3. **`sd_cpp_local` warns `a checkpoint or text encoder path is required`:**
   - **Cause:** Quantized `FLUX.1-schnell` `.gguf` files only contain the diffusion UNet and require companion `clip_l`, `t5xxl`, and `ae.safetensors` files in `models/`.
   - **Fix:** In `VISUAL_MODE=hybrid`, the engine automatically falls back to **Cloudflare Workers AI** (`@cf/black-forest-labs/flux-1-schnell`) + **NASA** footage so renders never fail.
4. **Docker build stalls copying multi-GB `models/`:**
   - **Cause:** `models/` missing from `.dockerignore` sends 6+ GB into the Docker build context.
   - **Fix:** Keep `models/` listed in `.dockerignore` — weights are mounted read-only at runtime via `./models:/MoneyPrinterTurbo/models:ro`.
5. **YouTube OAuth fails or says `Access blocked` on `localhost:8081`:**
   - **Cause:** Unverified Google Cloud OAuth apps reject sign-ins unless your channel email is added as a Test User, or port `8081` wasn't published.
   - **Fix:** Add your YouTube Google account under **OAuth consent screen -> Test users** in Google Cloud Console, and run with `--service-ports` on the first run.
6. **Scheduled Windows automation denied `docker compose` in sandbox:**
   - **Cause:** Windows Docker Desktop requires access to `\\.\pipe\docker_engine`, which sandboxed agents cannot invoke unattended.
   - **Fix:** Schedule `Run_Daily_Batch_Scheduled.bat` (`--catchup`) directly via **Windows Task Scheduler**.

---

## 🙏 Acknowledgments & Special Thanks

Huge thanks to the creators and open-source teams whose work makes a **$0/month** creator pipeline possible:

- **[Harry0703 / MoneyPrinterTurbo](https://github.com/harry0703/MoneyPrinterTurbo)** — Core video assembly, subtitle, and WebUI framework (`v1.3.11`).
- **[leejet / stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)** — Fast, MIT-licensed C/C++ local diffusion engine.
- **[hexgrad / Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)** — Natural, Apache-2.0 local neural TTS safe for commercial YouTube monetization.
- **[SYSTRAN / faster-whisper](https://github.com/SYSTRAN/faster-whisper)** — High-speed CTranslate2 Whisper transcription for word-level subtitles.
- **[NASA Open APIs & Image Library](https://images.nasa.gov/)** — Public-domain astronomical imagery, video, and APOD records.
- **[Black Forest Labs](https://blackforestlabs.ai/)**, **[Groq](https://groq.com/)**, **[Google Gemini](https://ai.google.dev/)**, and **[Cloudflare Workers AI](https://developers.cloudflare.com/workers-ai/)** — For open-weight `FLUX.1-schnell` and accessible free-tier inference.

---

## 💖 Support / Donations

If this project saved you time or helped launch your automated channel, consider supporting future open-source hardening & tools.
*(Replace `<YOUR_*_ADDRESS>` below in both the address column and `data=...` QR URL — GitHub automatically renders the updated QR code inside each dropdown.)*

| Network | Badge | Address | QR Code |
| :--- | :---: | :--- | :--- |
| **Ethereum (ETH)** | ![ETH](https://img.shields.io/badge/ETH-Ethereum-3C3C3D?style=for-the-badge&logo=ethereum&logoColor=white) | `<YOUR_ETH_ADDRESS>` | <details><summary>Show QR</summary><img src="https://api.qrserver.com/v1/create-qr-code/?size=180x180&data=ethereum:<YOUR_ETH_ADDRESS>" alt="ETH QR" /></details> |
| **Monero (XMR)** | ![XMR](https://img.shields.io/badge/XMR-Monero-FF6600?style=for-the-badge&logo=monero&logoColor=white) | `<YOUR_XMR_ADDRESS>` | <details><summary>Show QR</summary><img src="https://api.qrserver.com/v1/create-qr-code/?size=180x180&data=monero:<YOUR_XMR_ADDRESS>" alt="XMR QR" /></details> |
| **Bitcoin (BTC)** | ![BTC](https://img.shields.io/badge/BTC-Bitcoin-F7931A?style=for-the-badge&logo=bitcoin&logoColor=white) | `<YOUR_BTC_ADDRESS>` | <details><summary>Show QR</summary><img src="https://api.qrserver.com/v1/create-qr-code/?size=180x180&data=bitcoin:<YOUR_BTC_ADDRESS>" alt="BTC QR" /></details> |
