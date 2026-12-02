# Hardening & Feature Patches Applied to MoneyPrinterTurbo v1.3.11

Base commit: `harry0703/MoneyPrinterTurbo` tag `v1.3.11` (`3482168e8958a73c48656634c750a5ce459224df`).

## Patch 1: Docker & Application Security Hardening
- **`Dockerfile`**: Multi-stage build compiling `leejet/stable-diffusion.cpp` (MIT) from source pinned to verified commit `75b3b99053bd43c93fedd9077159c1d530a5bd4c` (newer than `master-584-0a7ae07` fixing CVE-2026-47748 and CVE-2026-47749), with `SD_BACKEND=cpu|cuda|vulkan` build-arg support (CPU Release default). Copies only the compiled `sd-cli` (+ `sd` symlink) binary into the final `python:3.12-slim` runtime stage (no compilers or build tools left behind), installs only `ffmpeg`, `espeak-ng`, `libsndfile1`, `fonts-dejavu-core`, `ca-certificates`, CPU PyTorch + `en_core_web_sm`, and switches runtime strictly to non-root `appuser` (UID `1000`).
- **`docker-compose.yml`**: Removed the unsafe `./:/MoneyPrinterTurbo` bind mount; replaced with scoped mounts (`./storage`, `./state`, `./models:ro`, `./assets/sfx:ro`, `model_cache`), `cap_drop: [ALL]`, `security_opt: [no-new-privileges:true]`, `read_only: true`, `tmpfs: [/tmp]`, and loopback-only ports (`127.0.0.1:8501`, `8080`, `8081`).
- **`app/utils/file_security.py`**: Enforced `Path.resolve().is_relative_to(...)` plus null-byte rejection on all path resolution.
- **`app/utils/logging_utils.py` & `app/controllers/base.py`**: Added `redact_secrets()` scrubbing `GEMINI_API_KEY`, `MPT_API_TOKEN`, `CLOUDFLARE_API_TOKEN`, `NANO_BANANA_API_KEY`, `GROQ_API_KEY`, and Bearer tokens from all logs/errors, plus `MPT_API_TOKEN` enforcement in `verify_token()`.
- **`app/controllers/v1/video.py`**: Hardened `delete_video()` to canonicalize `task_id` inside `utils.task_dir()` via `file_security.resolve_path_within_directory(..., require_file=False)`.
- **`app/config/config.py`**: Added graceful `EROFS`/`EACCES` handling for `load_config()` and `save_config()` under `read_only: true`.

## Patch 2: Monetization-Safe Kokoro-82M Local TTS
- **`pyproject.toml` & `requirements.txt`**: Added `kokoro==0.9.4`, `soundfile`, `numpy<2.0`, `pydantic`, `python-dotenv`, `google-api-python-client`, and `google-auth-oauthlib`; constrained Python to `>=3.11,<3.13`.
- **`app/services/voice.py`**: Replaced remote-only `kokoro_tts()` with local CPU `hexgrad/Kokoro-82M` (`KPipeline`, Apache-2.0) supporting `am_michael`, `am_adam`, `af_heart`, and `bm_george`; added commercial-license warning on `azure_tts_v1` (`edge-tts`).
- **`config.example.toml` & `webui/Main.py`**: Set `kokoro` (`kokoro:am_michael`), `subtitle_provider = "whisper"` (`base.en`, `int8` CPU), and `language = "en"` as defaults.

## Patch 3: Unified Offline `stable-diffusion.cpp` & Hybrid Visual Engine
- **`app/services/sd_cpp_provider.py`**: Unified `sd_cpp_local` provider invoking `/usr/local/bin/sd-cli` strictly via `subprocess.run([...], shell=False)` with sanitized prompts (`sanitize_cli_prompt()`), bounded timeouts, and strict `.gguf` / `.safetensors` model allowlist inside `/MoneyPrinterTurbo/models` (hard-rejecting `.ckpt`, `.pt`, `.pth`, `.pkl`, `.bin` and path traversal). Presets:
  - **Image Mode (CPU / 4–6 GB VRAM)**: `FLUX.1-schnell` `Q4_0` `.gguf` (Apache-2.0) animated via FFmpeg Ken Burns / zoom / impact shake.
  - **Video Mode (Optional 8+ GB VRAM GPU)**: `Wan2.1` / `Wan2.2` `.gguf`/`.safetensors` (Apache-2.0).
- **`app/services/hybrid_visual.py`**: Configurable `VISUAL_MODE` (`hybrid`, `local_only`, `nasa_only`) combining `sd_cpp_local` (or `cloudflare_flux` if no local `.gguf` weights are mounted yet) with verified NASA media, plus disabled-by-default `nano_banana_paid` (`gemini-nano-banana-2.1`) stub.
- **`app/services/nasa_provider.py`, `material.py`, `task.py`, `schema.py`**: Strict HTTPS-only allowlist (`images-api.nasa.gov`, `images-assets.nasa.gov`, `science.nasa.gov`, `apod.nasa.gov`, `api.cloudflare.com`, `api.groq.com`), manual redirect validation (`max 3`), `timeout=20`, and `120 MB` download cap.

## Patch 4: Style-Consistent Batch Orchestrator + Groq Primary + Gemini `AQ.` Fix
- **`batch_runner.py`, `app/models/llm_provider.py`, `app/services/llm.py`**:
  - Switched default `LLM_PROVIDER=groq` (`https://api.groq.com/openai/v1`, `openai/gpt-oss-120b` primary, `openai/gpt-oss-20b` fallback; deprecated `llama-3.3-70b-versatile` and `llama-3.1-8b-instant` blocked/upgraded).
  - Automatic Gemini Flash (`gemini-3.8-flash` / `gemini-2.5-flash`) fallback fixed for `AQ.` keys: explicit routing via `GEMINI_USE_VERTEXAI=false` (`generativelanguage.googleapis.com`) vs `true` (`aiplatform.googleapis.com`), never guessing by key prefix and always sending keys through `google-genai` SDK (`x-goog-api-key`).
  - Optional `ollama` offline fallback hook (`http://host.docker.internal:11434`).
  - Fixed per-Short `style_bible` and `seed_offset` across all 5–6 scene prompts, deduplication via `state/topic_history.json`, Kokoro-82M + `faster-whisper` + hybrid/NASA visuals + SFX, automatic `contains_synthetic_media` disclosure, and `storage/daily_batches/YYYY-MM-DD/batch_plan.json` output.

## Patch 5: Staggered YouTube Shorts Uploader
- **`app/services/youtube_uploader.py`**: Uploads scheduled private Shorts staggered 4 hours apart in UTC (`categoryId: "28"`, `selfDeclaredMadeForKids: False`, `containsSyntheticMedia`), using `state/client_secrets.json` & `state/token.json`, Docker OAuth on `port=8081` (`open_browser=False`), gated behind `UPLOAD_TO_YOUTUBE=false`.

## English Localization Sweep
- Translated code comments, docstrings, log/error strings, `config.example.toml` notes, and internal LLM prompt templates across `app/`, `webui/`, `config.example.toml`, scripts, and docs into idiomatic English and locked the default WebUI locale to `"en"`.
