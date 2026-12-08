#!/usr/bin/env python3
"""
Daily 5-Video Fact-Checked Space Shorts Batch Orchestrator for MoneyPrinterTurbo.

Drives MPT's patched Kokoro-82M TTS, faster-whisper subtitles, NASA media provider,
FFmpeg assembly (shell=False), and staggered YouTube Shorts uploader.
"""

from __future__ import annotations

import argparse
import datetime as dt
import difflib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from faster_whisper import WhisperModel
from google import genai
from google.genai import types
from loguru import logger
from pydantic import BaseModel, Field, field_validator, model_validator

from app.services import (
    hybrid_visual,
    nasa_provider,
    sd_cpp_provider,
    video_analyzer,
    voice,
    youtube_uploader,
)
from app.utils import file_security, utils
from app.utils.logging_utils import redact_secrets

ROOT_DIR = Path(__file__).resolve().parent
STORAGE_DIR = (ROOT_DIR / "storage").resolve()
DAILY_BATCHES_DIR = (STORAGE_DIR / "daily_batches").resolve()
STATE_DIR = (ROOT_DIR / "state").resolve()
ASSETS_SFX_DIR = (ROOT_DIR / "assets" / "sfx").resolve()
NASA_SFX_CACHE_DIR = (STATE_DIR / "nasa_sfx_cache").resolve()

SUPPORTED_AUDIO_EXTS = frozenset({".wav", ".mp3", ".ogg", ".flac", ".m4a"})
_HOOK_PREFIX_RE = re.compile(
    r"^\s*(what\s+if|suppose|what\s+would\s+happen\s+if|imagine)\b",
    re.IGNORECASE,
)
_BANNED_HOAX_RE = re.compile(
    r"\b(nasa\s+just\s+confirmed|earth\s+ends|doomsday|fuck\w*|shit\w*)\b",
    re.IGNORECASE,
)


STYLE_PHOTOREALISTIC_VFX = "Photorealistic IMAX Deep Space VFX"
STYLE_3D_ANIME = "High-Budget 3D Anime UE5 Cel-Shaded PBR"
DEFAULT_STYLE_BIBLE_PHOTOREAL = (
    "Photorealistic IMAX Deep Space VFX, 35mm anamorphic IMAX lens, "
    "high-contrast hard rim lighting, deep space obsidian palette with incandescent plasma glow"
)
DEFAULT_STYLE_BIBLE_ANIME = (
    "High-Budget 3D Anime UE5 Cel-Shaded PBR, 50mm virtual anamorphic lens, "
    "Unreal Engine 5 Lumen volumetric lighting, deep indigo & cyan cosmic palette"
)


def apply_style_bible(prompts: list[str], style_bible: str) -> list[str]:
    """Prepend a Short's unified style_bible once cleanly (avoids redundant CLIP/T5 truncation)."""
    bible = re.sub(r"\s+", " ", style_bible).strip()
    decorated: list[str] = []
    for p in prompts:
        cleaned = re.sub(r"\s+", " ", p).strip()
        if bible and bible.lower() not in cleaned.lower():
            decorated.append(f"{bible} | {cleaned}")
        else:
            decorated.append(cleaned)
    return decorated


def compute_contains_synthetic_media(
    *,
    visual_style: str,
    used_ai_visuals: bool,
    style_bible: str = "",
) -> bool:
    """
    Compute YouTube synthetic media disclosure automatically:
    - True whenever photorealistic AI visuals (sd_cpp_local or cloudflare_flux) depict realistic space/Earth events.
    - False for pure NASA public-domain footage OR clearly stylized 3D anime.
    """
    if not used_ai_visuals:
        return False
    combined = f"{visual_style} {style_bible}".lower()
    if "3d anime" in combined or "cel-shaded" in combined:
        return False
    return True


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------


class ShortScript(BaseModel):
    """Schema for a single Space Short inside the daily 5-video batch."""

    video_index: int = Field(ge=1, le=5)
    topic: str = Field(min_length=5, max_length=140)
    genre: Literal["Real Science", "Hard Sci-Fi"]
    visual_style: Literal[
        "Photorealistic IMAX Deep Space VFX",
        "High-Budget 3D Anime UE5 Cel-Shaded PBR",
    ] = STYLE_PHOTOREALISTIC_VFX
    style_bible: str = Field(
        default="",
        max_length=320,
        description=(
            "Fixed lighting, camera lens, color palette, and rendering style anchored to "
            "'Photorealistic IMAX Deep Space VFX' or 'High-Budget 3D Anime UE5 Cel-Shaded PBR'."
        ),
    )
    seed_offset: int = Field(default=1000, ge=0, le=999999)
    visual_source_mix: Literal["hybrid_nasa_ai", "ai_only", "nasa_only"] = "hybrid_nasa_ai"
    fact_check_sources: list[str] = Field(min_length=1, max_length=5)
    contains_synthetic_media: bool = False
    narration_script: str = Field(
        description=(
            "175-215 spoken words (~80s runtime) starting with 'What if...', 'Suppose...', "
            "'What would happen if...', or 'Imagine...', ending cleanly for a seamless loop."
        )
    )
    scene_image_prompts: list[str] = Field(
        min_length=5,
        max_length=10,
        description=(
            "8-10 chronological 9:16 vertical visual prompts aligned beat-for-beat to narration_script."
        ),
    )
    nasa_search_queries: list[str] = Field(min_length=2, max_length=6)
    sfx_mood: Literal["explosion", "riser", "ambient", "plasma"] = "ambient"
    title: str = Field(max_length=55)
    description: str = Field(max_length=450)
    tags: list[str] = Field(min_length=12, max_length=15)

    @field_validator("title", mode="before")
    @classmethod
    def clamp_title_length(cls, value: object) -> str:
        text = re.sub(r"\s+", " ", str(value or "")).strip()
        if len(text) <= 55:
            return text
        cut = text[:55].rsplit(" ", 1)[0].strip(" ,;:-")
        return cut if len(cut) >= 10 else text[:55].strip()

    @field_validator("tags", mode="before")
    @classmethod
    def normalize_tags(cls, value: object) -> list[str]:
        raw = [str(t).strip() for t in (value if isinstance(value, list) else []) if str(t).strip()]
        seen: dict[str, str] = {}
        for item in raw:
            seen.setdefault(item.lower(), item)
        for fallback in ("Space", "Astrophysics", "NASA", "Cosmos", "Astronomy", "Shorts", "Universe", "Science"):
            if len(seen) >= 12:
                break
            seen.setdefault(fallback.lower(), fallback)
        return list(seen.values())[:15]

    @model_validator(mode="after")
    def validate_compliance(self) -> "ShortScript":
        combined = f"{self.title} {self.description} {self.narration_script}"
        bad = _BANNED_HOAX_RE.search(combined)
        if bad:
            raise ValueError(f"Prohibited clickbait/profanity phrase: '{bad.group(0)}'")
        if not _HOOK_PREFIX_RE.search(self.narration_script):
            raise ValueError(
                "narration_script must open with a curiosity hook ('What if...', 'Suppose...', 'What would happen if...', or 'Imagine...')."
            )
        if self.genre == "Hard Sci-Fi":
            self.visual_style = STYLE_3D_ANIME
        if not self.style_bible.strip():
            self.style_bible = (
                DEFAULT_STYLE_BIBLE_ANIME
                if self.visual_style == STYLE_3D_ANIME
                else DEFAULT_STYLE_BIBLE_PHOTOREAL
            )
        if self.seed_offset == 1000:
            self.seed_offset = self.video_index * 1000
        self.scene_image_prompts = apply_style_bible(self.scene_image_prompts, self.style_bible)
        self.contains_synthetic_media = compute_contains_synthetic_media(
            visual_style=self.visual_style,
            style_bible=self.style_bible,
            used_ai_visuals=(self.visual_source_mix != "nasa_only"),
        )
        if "#shorts" not in self.description.lower():
            self.description = f"{self.description.rstrip()} #Shorts"[:450]
        if "nasa" not in self.description.lower():
            self.description = f"{self.description.rstrip()} Media: NASA."[:450]
        return self


class DailyBatch(BaseModel):
    """Strict 5-video daily batch: Shorts 1-4 Real Science, Short 5 Hard Sci-Fi."""

    shorts: list[ShortScript] = Field(min_length=5, max_length=5)

    @model_validator(mode="after")
    def validate_batch_mix(self) -> "DailyBatch":
        real_shorts = [item for item in self.shorts if item.genre == "Real Science"]
        scifi_shorts = [item for item in self.shorts if item.genre == "Hard Sci-Fi"]
        if len(real_shorts) != 4 or len(scifi_shorts) != 1:
            raise ValueError(
                f"DailyBatch requires 4 Real Science and 1 Hard Sci-Fi shorts; got {len(real_shorts)} and {len(scifi_shorts)}."
            )

        # Enforce High-Budget 3D Anime UE5 Cel-Shaded PBR on Hard Sci-Fi Short + 1-2 Real Science Shorts.
        anime_real = [s for s in real_shorts if s.visual_style == STYLE_3D_ANIME]
        if not anime_real:
            real_shorts[-1].visual_style = STYLE_3D_ANIME
            real_shorts[-1].style_bible = DEFAULT_STYLE_BIBLE_ANIME
            real_shorts[-1].scene_image_prompts = apply_style_bible(
                real_shorts[-1].scene_image_prompts, real_shorts[-1].style_bible
            )
        elif len(anime_real) > 2:
            for extra in anime_real[2:]:
                extra.visual_style = STYLE_PHOTOREALISTIC_VFX
                extra.style_bible = DEFAULT_STYLE_BIBLE_PHOTOREAL
                extra.scene_image_prompts = apply_style_bible(
                    extra.scene_image_prompts, extra.style_bible
                )

        for item in self.shorts:
            item.contains_synthetic_media = compute_contains_synthetic_media(
                visual_style=item.visual_style,
                style_bible=item.style_bible,
                used_ai_visuals=(item.visual_source_mix != "nasa_only"),
            )
        return self


# ---------------------------------------------------------------------------
# State Deduplication
# ---------------------------------------------------------------------------


def load_topic_history(history_path: Path) -> list[dict[str, str]]:
    safe = Path(
        file_security.resolve_path_within_directory(
            str(STATE_DIR), str(history_path), require_file=False
        )
    )
    if not safe.exists():
        return []
    try:
        data = json.loads(safe.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        return []


def save_topic_history(history_path: Path, entries: list[dict[str, str]]) -> None:
    safe = Path(
        file_security.resolve_path_within_directory(
            str(STATE_DIR), str(history_path), require_file=False
        )
    )
    safe.parent.mkdir(parents=True, exist_ok=True)
    safe.write_text(json.dumps(entries[-60:], indent=2), encoding="utf-8")


GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
GROQ_PRIMARY_MODEL = "openai/gpt-oss-120b"
GROQ_FALLBACK_MODEL = "openai/gpt-oss-20b"
DEPRECATED_GROQ_MODELS = frozenset({"llama-3.3-70b-versatile", "llama-3.1-8b-instant"})

GEMINI_DEFAULT_MODEL = "gemini-3.8-flash"
GEMINI_FALLBACK_MODEL = "gemini-2.5-flash"
GEMINI_AISTUDIO_BASE_URL = "https://generativelanguage.googleapis.com"
GEMINI_VERTEX_BASE_URL = "https://aiplatform.googleapis.com"

OLLAMA_DEFAULT_BASE_URL = "http://host.docker.internal:11434"


# ---------------------------------------------------------------------------
# LLM Script Generation (Groq Primary + Fixed Gemini AQ. + Ollama Hook)
# ---------------------------------------------------------------------------


def _resolve_groq_model(configured: str | None) -> str:
    candidate = (configured or "").strip()
    if not candidate or candidate.lower() in DEPRECATED_GROQ_MODELS:
        return GROQ_PRIMARY_MODEL
    return candidate


def _extract_json_payload(raw_text: str) -> str:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    return text


def _compact_json_schema(schema_cls: type[BaseModel]) -> dict:
    """Strip redundant string description/title metadata from JSON schema while keeping field properties."""
    def _prune(node):
        if isinstance(node, dict):
            return {
                k: _prune(v)
                for k, v in node.items()
                if not (k in ("description", "title") and isinstance(v, str))
            }
        if isinstance(node, list):
            return [_prune(x) for x in node]
        return node

    return _prune(schema_cls.model_json_schema())


class CatchupBatchPlan(BaseModel):
    """Single-call multi-day catch-up schema containing 1 DailyBatch per missed day."""

    batches: list[DailyBatch] = Field(min_length=1, max_length=3)


def _is_duplicate_topic(topic: str, seen_topics: list[str]) -> bool:
    norm = re.sub(r"[^a-z0-9]+", " ", (topic or "").lower()).strip()
    if not norm:
        return True
    for old in seen_topics[-120:]:
        old_norm = re.sub(r"[^a-z0-9]+", " ", str(old or "").lower()).strip()
        if not old_norm:
            continue
        if norm == old_norm or difflib.SequenceMatcher(None, norm, old_norm).ratio() >= 0.72:
            return True
    return False


def build_gemini_client(api_key: str, *, use_vertexai: bool | None = None) -> genai.Client:
    """
    Create google-genai Client using explicit GEMINI_USE_VERTEXAI routing (never AQ. prefix).
    Passes plain API keys via SDK headers (x-goog-api-key), never Authorization: Bearer.
    """
    if use_vertexai is None:
        use_vertexai = os.getenv("GEMINI_USE_VERTEXAI", "false").strip().lower() == "true"
    base_url = GEMINI_VERTEX_BASE_URL if use_vertexai else GEMINI_AISTUDIO_BASE_URL
    return genai.Client(
        vertexai=bool(use_vertexai),
        api_key=api_key,
        http_options=types.HttpOptions(base_url=base_url),
    )


def _generate_batch_with_groq(
    system_prompt: str,
    user_prompt: str,
    *,
    schema_cls: type[BaseModel] = DailyBatch,
) -> BaseModel:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key.startswith("your_"):
        raise RuntimeError("GROQ_API_KEY is missing.")

    endpoint = nasa_provider.validate_nasa_url(GROQ_ENDPOINT)
    primary = _resolve_groq_model(os.getenv("GROQ_MODEL"))
    models_to_try = [primary] if primary == GROQ_FALLBACK_MODEL else [primary, GROQ_FALLBACK_MODEL]
    compact_schema = _compact_json_schema(schema_cls)
    schema_hint = json.dumps(compact_schema, separators=(",", ":"), ensure_ascii=False)
    full_user_prompt = (
        f"{user_prompt}\n\n"
        f"CRITICAL: Return strictly valid JSON matching {schema_cls.__name__} schema below.\n"
        f"Schema:{schema_hint}"
    )

    last_err: Exception | None = None
    for model_id in models_to_try:
        for rf in (
            {"type": "json_object"},
            {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_cls.__name__,
                    "strict": False,
                    "schema": compact_schema,
                },
            },
        ):
            try:
                resp = nasa_provider.safe_visual_request(
                    "POST",
                    endpoint,
                    json_payload={
                        "model": model_id,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": full_user_prompt},
                        ],
                        "response_format": rf,
                        "temperature": 0.7,
                        "max_tokens": 6000,
                    },
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    timeout=(15, 120),
                )
                try:
                    data = resp.json()
                finally:
                    resp.close()
                content = data["choices"][0]["message"]["content"]
                return schema_cls.model_validate_json(_extract_json_payload(content))
            except Exception as exc:
                last_err = exc
                logger.warning(redact_secrets(f"Groq model '{model_id}' attempt failed: {exc}"))
    raise RuntimeError(redact_secrets(f"Groq batch generation failed: {last_err}"))


def _generate_batch_with_gemini(
    system_prompt: str,
    user_prompt: str,
    *,
    schema_cls: type[BaseModel] = DailyBatch,
) -> BaseModel:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise RuntimeError("GEMINI_API_KEY is missing.")

    client = build_gemini_client(api_key)
    primary = os.getenv("GEMINI_MODEL", GEMINI_DEFAULT_MODEL).strip() or GEMINI_DEFAULT_MODEL
    models_to_try = [primary] if primary == GEMINI_FALLBACK_MODEL else [primary, GEMINI_FALLBACK_MODEL]

    last_err: Exception | None = None
    for model_id in models_to_try:
        try:
            response = client.models.generate_content(
                model=model_id,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    response_mime_type="application/json",
                    response_schema=schema_cls,
                    temperature=0.8,
                ),
            )
            if response.parsed is not None and isinstance(response.parsed, schema_cls):
                return response.parsed
            return schema_cls.model_validate_json(_extract_json_payload(response.text or ""))
        except Exception as exc:
            last_err = exc
            logger.warning(redact_secrets(f"Gemini model '{model_id}' attempt failed: {exc}"))
    raise RuntimeError(redact_secrets(f"Gemini batch generation failed: {last_err}"))


def _generate_batch_with_cloudflare(
    system_prompt: str,
    user_prompt: str,
    *,
    schema_cls: type[BaseModel] = DailyBatch,
) -> BaseModel:
    acct = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    token = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    if not acct or not token:
        raise RuntimeError("CLOUDFLARE_ACCOUNT_ID or CLOUDFLARE_API_TOKEN is missing.")
    model = (
        os.getenv("CLOUDFLARE_TEXT_MODEL", "@cf/meta/llama-3.3-70b-instruct-fp8-fast").strip()
        or "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
    )
    endpoint = nasa_provider.validate_nasa_url(
        f"https://api.cloudflare.com/client/v4/accounts/{acct}/ai/run/{model}"
    )
    schema_hint = json.dumps(_compact_json_schema(schema_cls), separators=(",", ":"), ensure_ascii=False)
    resp = nasa_provider.safe_visual_request(
        "POST",
        endpoint,
        json_payload={
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": (
                        f"{user_prompt}\n\n"
                        f"CRITICAL: Return strictly raw JSON matching {schema_cls.__name__} (no markdown fences).\n"
                        f"Schema:{schema_hint}"
                    ),
                },
            ],
            "max_tokens": 8192,
            "temperature": 0.7,
        },
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        timeout=(15, 180),
    )
    try:
        payload = resp.json()
    finally:
        resp.close()
    raw = (payload.get("result") or {}).get("response")
    if isinstance(raw, dict):
        return schema_cls.model_validate(raw)
    return schema_cls.model_validate_json(_extract_json_payload(str(raw or "")))


def _generate_batch_with_ollama(
    system_prompt: str,
    user_prompt: str,
    *,
    schema_cls: type[BaseModel] = DailyBatch,
) -> BaseModel:
    import requests

    base_url = (os.getenv("OLLAMA_BASE_URL", "").strip() or OLLAMA_DEFAULT_BASE_URL).rstrip("/")
    model_id = os.getenv("OLLAMA_MODEL", "qwen2.5:14b").strip() or "qwen2.5:14b"
    schema_hint = json.dumps(_compact_json_schema(schema_cls), separators=(",", ":"), ensure_ascii=False)
    resp = requests.post(
        f"{base_url}/v1/chat/completions",
        json={
            "model": model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"{user_prompt}\n\nSchema:{schema_hint}"},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.7,
        },
        allow_redirects=False,
        timeout=(10, 240),
    )
    resp.raise_for_status()
    try:
        data = resp.json()
    finally:
        resp.close()
    content = data["choices"][0]["message"]["content"]
    return schema_cls.model_validate_json(_extract_json_payload(content))


def _core_director_system_prompt(count_label: str) -> str:
    return (
        "You are an elite YouTube Shorts Creative Director and Astrophysicist Fact-Checker. "
        f"Generate {count_label} completely unique Space/Astrophysics Shorts grounded in the provided NASA records:\n"
        "- In every daily batch of 5: Shorts 1-4 MUST have genre='Real Science' mixing real NASA footage "
        "with AI-imagined physics visualizations; Short 5 MUST have genre='Hard Sci-Fi' (a fresh, NEVER-REPEATED speculative physics premise).\n"
        "- Assign visual_style='High-Budget 3D Anime UE5 Cel-Shaded PBR' to Short 5 and 1-2 Real Science Shorts; "
        "assign visual_style='Photorealistic IMAX Deep Space VFX' to the remaining Real Science Shorts.\n"
        "- Provide a distinct seed_offset and concise style_bible (lighting, lens, palette).\n"
        "- TARGET RUNTIME = 80 SECONDS: Every narration_script MUST be 175-215 spoken words (~75-85s spoken length), "
        "open immediately with 'What if...', 'Suppose...', 'What would happen if...', or 'Imagine...', "
        "and NEVER use AI-slop filler ('in this short', 'you'll watch', 'the animation bridges', 'buckle up', 'mind-blowing', 'let's dive in').\n"
        "- CHRONOLOGICAL VISUAL BEATS: For every Short, write 8-10 specific, non-repetitive 9:16 scene_image_prompts "
        "that strictly match the unfolding timeline of narration_script from opening hook to climax.\n"
        "- Provide 3-5 concrete 1-3 word NASA image/video search terms matching the exact cosmic phenomenon.\n"
        "- Never repeat any topic in the recent exclusion list. No tragedies, hoaxes, or clickbait.\n"
        "- YOUTUBE SEO: High-CTR title (<= 55 chars), keyword-rich 2-3 sentence description with NASA/JPL credit + #Shorts #Space #Astrophysics #Astronomy, and 12-15 targeted tags."
    )


def _run_llm_fallback_chain(
    system_prompt: str,
    user_prompt: str,
    *,
    schema_cls: type[BaseModel] = DailyBatch,
) -> BaseModel:
    preferred = os.getenv("LLM_PROVIDER", "groq").strip().lower() or "groq"
    if preferred == "ollama":
        order = ["ollama", "groq", "gemini", "cloudflare"]
    elif preferred == "gemini":
        order = ["gemini", "groq", "cloudflare"]
    elif preferred == "cloudflare":
        order = ["cloudflare", "groq", "gemini"]
    else:
        order = ["groq", "gemini", "cloudflare"]
    if os.getenv("OLLAMA_FALLBACK_ENABLED", "false").strip().lower() == "true" and "ollama" not in order:
        order.append("ollama")

    runners = {
        "groq": _generate_batch_with_groq,
        "gemini": _generate_batch_with_gemini,
        "cloudflare": _generate_batch_with_cloudflare,
        "ollama": _generate_batch_with_ollama,
    }
    errors: list[str] = []
    for name in order:
        try:
            return runners[name](system_prompt, user_prompt, schema_cls=schema_cls)
        except Exception as exc:
            msg = redact_secrets(f"{name}: {exc}")
            logger.warning(f"LLM provider fallback from {msg}")
            errors.append(msg)

    raise RuntimeError("All configured LLM providers failed: " + " | ".join(errors))


def generate_daily_batch(
    apod_records: list[dict[str, str]],
    recent_topics: list[str],
) -> DailyBatch:
    """
    Generate 5 fact-grounded ~80s Space Shorts using Groq (default) with Gemini,
    Cloudflare Workers AI, and optional offline Ollama fallbacks.
    """
    compact_apod = [
        {"date": r.get("date", ""), "title": r.get("title", ""), "summary": r.get("explanation", "")[:200]}
        for r in apod_records[:4]
    ]
    system_prompt = _core_director_system_prompt("a 5-Short batch")
    user_prompt = (
        f"Recent NASA APOD:\n{json.dumps(compact_apod, ensure_ascii=False)}\n\n"
        f"Recently covered topics (DO NOT REPEAT OR PARAPHRASE ANY):\n{json.dumps(recent_topics[-80:], ensure_ascii=False)}\n\n"
        "Output 1 DailyBatch with EXACTLY 5 completely distinct Space Shorts (video_index 1..5)."
    )
    return _run_llm_fallback_chain(system_prompt, user_prompt, schema_cls=DailyBatch)


def generate_multi_day_catchup_batches(
    apod_records: list[dict[str, str]],
    recent_topics: list[str],
    day_count: int,
) -> list[DailyBatch]:
    """Generate multiple missed DailyBatches in a single batched LLM call to minimize token usage."""
    count = max(1, min(int(day_count), 3))
    if count == 1:
        return [generate_daily_batch(apod_records, recent_topics)]

    compact_apod = [
        {"date": r.get("date", ""), "title": r.get("title", ""), "summary": r.get("explanation", "")[:180]}
        for r in apod_records[:4]
    ]
    system_prompt = _core_director_system_prompt(f"{count} daily batches (5 distinct Shorts each)")
    user_prompt = (
        f"Recent NASA APOD:\n{json.dumps(compact_apod, ensure_ascii=False)}\n\n"
        f"Recently covered topics (DO NOT REPEAT OR PARAPHRASE ANY across ANY day):\n{json.dumps(recent_topics[-80:], ensure_ascii=False)}\n\n"
        f"Output CatchupBatchPlan with EXACTLY {count} DailyBatch objects in 'batches' ({count * 5} completely unique Shorts total)."
    )
    try:
        plan = _run_llm_fallback_chain(system_prompt, user_prompt, schema_cls=CatchupBatchPlan)
        if len(plan.batches) >= count:
            logger.success(f"Single-call catch-up generated all {count} batches ({count * 5} Shorts) cleanly.")
            return list(plan.batches[:count])
    except Exception as exc:
        logger.warning(redact_secrets(f"Single-call multi-day catch-up fell back to per-day generation ({exc})."))

    batches: list[DailyBatch] = []
    seen = list(recent_topics)
    for _ in range(count):
        b = generate_daily_batch(apod_records, seen)
        batches.append(b)
        seen.extend(s.topic for s in b.shorts)
    return batches


# ---------------------------------------------------------------------------
# Subtitles, SFX & FFmpeg Assembly (shell=False)
# ---------------------------------------------------------------------------


def _run_ffmpeg(args: list[str], cwd: Path) -> None:
    ffmpeg_bin = utils.get_ffmpeg_binary() or "ffmpeg"
    safe_cwd = Path(
        file_security.resolve_path_within_directory(
            str(DAILY_BATCHES_DIR), str(cwd), require_file=False
        )
    )
    res = subprocess.run(
        [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error", *args],
        cwd=str(safe_cwd),
        shell=False,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg failed ({res.returncode}): {res.stderr.strip()}")


def _format_ass_ts(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    cs = min(99, int(round((sec - int(sec)) * 100)))
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def align_whisper_to_script(
    whisper_words: list[tuple[float, float, str]],
    script_text: str,
) -> list[tuple[float, float, str]]:
    """Map faster-whisper timestamps onto exact narration_script spelling (protecting scientific terms)."""
    script_tokens = [t for t in (script_text or "").split() if t.strip()]
    if not script_tokens or not whisper_words:
        return whisper_words

    norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    w_norm = [norm(w[2]) for w in whisper_words]
    s_norm = [norm(t) for t in script_tokens]

    aligned: list[tuple[float, float, str]] = []
    matcher = difflib.SequenceMatcher(None, w_norm, s_norm, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if j1 == j2:
            continue
        if tag == "equal":
            for wi, si in zip(range(i1, i2), range(j1, j2)):
                aligned.append((whisper_words[wi][0], whisper_words[wi][1], script_tokens[si]))
            continue
        count = j2 - j1
        if i2 > i1:
            t_start = whisper_words[i1][0]
            t_end = max(t_start + 0.12 * count, whisper_words[i2 - 1][1])
        else:
            t_start = aligned[-1][1] if aligned else 0.0
            t_end = t_start + 0.25 * count
        step = max(0.08, (t_end - t_start) / count)
        for offset, si in enumerate(range(j1, j2)):
            aligned.append((t_start + offset * step, t_start + (offset + 1) * step, script_tokens[si]))
    return aligned


def build_whisper_ass_captions(
    whisper_model: WhisperModel,
    audio_path: Path,
    ass_path: Path,
    video_dir: Path,
    *,
    script_text: str = "",
) -> Path:
    """Transcribe narration using int8 faster-whisper and emit safe-zone kinetic word-highlighted ASS captions."""
    import soundfile as sf

    wav_16k = video_dir / "voice_16k.wav"
    try:
        _run_ffmpeg(["-i", audio_path.name, "-ar", "16000", "-ac", "1", wav_16k.name], cwd=video_dir)
        samples, _sr = sf.read(str(wav_16k), dtype="float32")
    finally:
        wav_16k.unlink(missing_ok=True)

    segments, _ = whisper_model.transcribe(samples, beam_size=5, word_timestamps=True)
    raw_words: list[tuple[float, float, str]] = []
    for seg in segments:
        if seg.words:
            for w in seg.words:
                tok = w.word.strip()
                if tok:
                    raw_words.append((float(w.start), float(w.end), tok))
        else:
            toks = seg.text.strip().split()
            if toks:
                step = max(0.1, (float(seg.end) - float(seg.start)) / len(toks))
                for idx, tok in enumerate(toks):
                    raw_words.append((float(seg.start) + idx * step, float(seg.start) + (idx + 1) * step, tok))

    words = align_whisper_to_script(raw_words, script_text) if script_text else raw_words

    # White unfilled -> Gold (&H0000D7FF) active word sweep inside Shorts safe zone (MarginR=200, MarginV=460)
    header = (
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 1080\nPlayResY: 1920\n\n"
        "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, "
        "Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: ShortsBold,DejaVu Sans,68,&H0000D7FF,&H00FFFFFF,&H00000000,&H90000000,-1,0,0,0,"
        "100,100,1,0,1,6,2,2,80,200,460,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    lines: list[str] = []
    for i in range(0, len(words), 3):
        grp = words[i : i + 3]
        start_t = grp[0][0]
        end_t = max(grp[-1][1], start_t + 0.30)
        parts: list[str] = []
        for w_start, w_end, tok in grp:
            dur_cs = max(8, int(round(max(0.08, w_end - w_start) * 100)))
            safe_tok = tok.upper().replace("{", "\\{").replace("}", "\\}")
            parts.append(f"{{\\kf{dur_cs}}}{safe_tok}")
        kinetic_text = "{\\fad(60,60)}" + " ".join(parts)
        lines.append(
            f"Dialogue: 0,{_format_ass_ts(start_t)},{_format_ass_ts(end_t)},"
            f"ShortsBold,,0,0,0,,{kinetic_text}"
        )
    ass_path.write_text(header + "\n".join(lines) + "\n", encoding="utf-8")
    return ass_path


def resolve_sfx_bed(sfx_mood: str, video_dir: Path) -> Path:
    """Use local CC0 SFX from assets/sfx/, falling back to NASA plasma-wave audio or synth."""
    if ASSETS_SFX_DIR.exists():
        local_files = [
            p for p in sorted(ASSETS_SFX_DIR.iterdir())
            if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_EXTS
        ]
        if local_files:
            chosen = next((p for p in local_files if sfx_mood.lower() in p.stem.lower()), local_files[0])
            dest = video_dir / f"sfx_bed{chosen.suffix.lower()}"
            dest.write_bytes(chosen.read_bytes())
            return dest

    NASA_SFX_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached = next(
        (p for p in NASA_SFX_CACHE_DIR.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_EXTS),
        None,
    )
    if cached is None:
        try:
            resp = nasa_provider.safe_nasa_get(
                nasa_provider.NASA_SEARCH_ENDPOINT,
                params={"q": "plasma wave voyager space sound", "media_type": "audio", "page_size": 5},
            )
            items = resp.json().get("collection", {}).get("items", [])
            resp.close()
            for item in items:
                data_list = item.get("data") or [{}]
                nasa_id = str(data_list[0].get("nasa_id", "")).strip()
                if not nasa_id:
                    continue
                asset_resp = nasa_provider.safe_nasa_get(
                    nasa_provider.NASA_ASSET_ENDPOINT.format(nasa_id=nasa_id)
                )
                urls = [
                    u.get("href") for u in asset_resp.json().get("collection", {}).get("items", [])
                    if isinstance(u, dict) and isinstance(u.get("href"), str)
                ]
                asset_resp.close()
                audio_url = next(
                    (u for u in urls if Path(u.split("?")[0]).suffix.lower() in SUPPORTED_AUDIO_EXTS),
                    None,
                )
                if audio_url:
                    ext = Path(audio_url.split("?")[0]).suffix.lower()
                    cached = nasa_provider.safe_download_nasa_file(
                        audio_url, NASA_SFX_CACHE_DIR / f"nasa_plasma_wave{ext}", STATE_DIR
                    )
                    break
        except Exception as exc:
            logger.warning(f"NASA audio fallback unavailable ({exc}); synthesizing ambient bed.")

    if cached is not None and cached.exists():
        dest = video_dir / f"sfx_bed{cached.suffix.lower()}"
        dest.write_bytes(cached.read_bytes())
        return dest

    synth = video_dir / "sfx_bed.wav"
    _run_ffmpeg(
        ["-f", "lavfi", "-i", "sine=frequency=55:sample_rate=24000:duration=10", "-af", "lowpass=f=120", synth.name],
        cwd=video_dir,
    )
    return synth


def _probe_clip_duration(clip_path: Path, cwd: Path) -> float | None:
    ffmpeg_bin = utils.get_ffmpeg_binary() or "ffmpeg"
    ffprobe_bin = str(Path(ffmpeg_bin).with_name("ffprobe"))
    if not Path(ffprobe_bin).exists():
        ffprobe_bin = "ffprobe"
    try:
        res = subprocess.run(
            [
                ffprobe_bin, "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", clip_path.name,
            ],
            cwd=str(cwd),
            shell=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
        val = float(res.stdout.strip())
        return val if val > 0.5 else None
    except Exception:
        return None


def render_short_mp4(
    *,
    clip_paths: list[Path],
    voice_path: Path,
    sfx_path: Path,
    ass_path: Path,
    duration_sec: float,
    video_dir: Path,
    out_name: str,
) -> Path:
    """Concatenate/crossfade normalized 1080x1920 clips, mix 100% VO + 25% SFX, and burn .ass captions."""
    if not clip_paths:
        fallback = video_dir / "fallback.mp4"
        _run_ffmpeg(
            ["-f", "lavfi", "-i", f"color=c=0x050814:s=1080x1920:r=30:d={max(duration_sec + 0.5, 5.0):.2f}", "-c:v", "libx264", "-pix_fmt", "yuv420p", fallback.name],
            cwd=video_dir,
        )
        clip_paths = [fallback]

    out_mp4 = video_dir / out_name
    durations = [_probe_clip_duration(p, video_dir) for p in clip_paths] if len(clip_paths) >= 2 else []
    use_xfade = (
        2 <= len(clip_paths) <= 24
        and all(d is not None and d >= 2.0 for d in durations)
    )

    if use_xfade:
        fade_sec = 0.30
        inputs: list[str] = []
        for p in clip_paths:
            inputs.extend(["-i", p.name])
        voice_idx = len(clip_paths)
        sfx_idx = len(clip_paths) + 1
        inputs.extend(["-i", voice_path.name, "-stream_loop", "-1", "-i", sfx_path.name])

        transitions = ("smoothleft", "fadeblack", "dissolve", "wipeleft", "smoothup", "slideright")
        filter_parts: list[str] = [
            f"[{i}:v]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,fps=60,format=yuv420p,setsar=1,settb=AVTB[v{i}]"
            for i in range(len(clip_paths))
        ]
        offset = float(durations[0]) - fade_sec
        prev_label = "v0"
        for i in range(1, len(clip_paths)):
            out_label = f"xf{i}"
            trans_name = transitions[(i - 1) % len(transitions)]
            filter_parts.append(
                f"[{prev_label}][v{i}]xfade=transition={trans_name}:duration={fade_sec:.2f}:offset={max(0.5, offset):.2f}[{out_label}]"
            )
            prev_label = out_label
            offset += float(durations[i]) - fade_sec

        filter_parts.extend(
            [
                f"[{prev_label}]tpad=stop_mode=clone:stop_duration=3,eq=contrast=1.04:saturation=1.08,ass={ass_path.name}[vout]",
                f"[{voice_idx}:a]aresample=48000,asplit=2[vo_mix][vo_sc]",
                f"[{sfx_idx}:a]aresample=48000,volume=0.35[sfx_raw]",
                "[sfx_raw][vo_sc]sidechaincompress=threshold=0.02:ratio=6:attack=20:release=250[sfx_ducked]",
                "[vo_mix][sfx_ducked]amix=inputs=2:duration=first:normalize=0,loudnorm=I=-14:TP=-1.5:LRA=11[aout]",
            ]
        )
        sd_cpp_provider.run_ffmpeg_with_nvenc_fallback(
            input_args=inputs,
            vf_or_filter=["-filter_complex", ";".join(filter_parts), "-map", "[vout]", "-map", "[aout]"],
            output_args=[
                "-t", f"{duration_sec + 0.5:.2f}",
                "-r", "60", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
                out_mp4.name,
            ],
            cwd=video_dir,
            timeout=300,
        )
        return out_mp4

    concat_txt = video_dir / "clips.txt"
    concat_txt.write_text("\n".join(f"file '{p.name}'" for p in clip_paths) + "\n", encoding="utf-8")

    filter_single = (
        f"[0:v]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,fps=60,format=yuv420p,setsar=1,eq=contrast=1.04:saturation=1.08,ass={ass_path.name}[vout];"
        "[1:a]aresample=48000,asplit=2[vo_mix][vo_sc];"
        "[2:a]aresample=48000,volume=0.35[sfx_raw];"
        "[sfx_raw][vo_sc]sidechaincompress=threshold=0.02:ratio=6:attack=20:release=250[sfx_ducked];"
        "[vo_mix][sfx_ducked]amix=inputs=2:duration=first:normalize=0,loudnorm=I=-14:TP=-1.5:LRA=11[aout]"
    )
    sd_cpp_provider.run_ffmpeg_with_nvenc_fallback(
        input_args=[
            "-f", "concat", "-safe", "0", "-i", concat_txt.name,
            "-i", voice_path.name,
            "-stream_loop", "-1", "-i", sfx_path.name,
        ],
        vf_or_filter=["-filter_complex", filter_single, "-map", "[vout]", "-map", "[aout]"],
        output_args=[
            "-t", f"{duration_sec + 0.5:.2f}",
            "-r", "60", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
            out_mp4.name,
        ],
        cwd=video_dir,
        timeout=300,
    )
    return out_mp4


def run_batch(
    dry_run: bool = False,
    target_date_str: str | None = None,
    start_offset_hours: int = 1,
    pre_generated_batch: DailyBatch | None = None,
) -> Path:
    """Execute the full 5-Short (~80s) daily batch workflow, analyze for AI slop, and return batch_plan.json."""
    load_dotenv()
    DAILY_BATCHES_DIR.mkdir(parents=True, exist_ok=True)
    STATE_DIR.mkdir(parents=True, exist_ok=True)

    today_str = target_date_str or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    batch_dir = Path(
        file_security.resolve_path_within_directory(
            str(DAILY_BATCHES_DIR), str(DAILY_BATCHES_DIR / today_str), require_file=False
        )
    )
    batch_dir.mkdir(parents=True, exist_ok=True)

    history_path = STATE_DIR / "topic_history.json"
    history = load_topic_history(history_path)
    recent_topics = [h.get("topic", "") for h in history if h.get("topic")]

    with nasa_provider.nasa_batch_session():
        if pre_generated_batch is not None:
            batch = pre_generated_batch
        else:
            apod_records = nasa_provider.fetch_nasa_apod_records(limit=5)
            batch = generate_daily_batch(apod_records, recent_topics)

        voice_id = os.getenv("KOKORO_VOICE", "am_michael").strip() or "am_michael"
        whisper_model = None if dry_run else WhisperModel("base.en", device="cpu", compute_type="int8")

        plan_items: list[dict] = []
        try:
            with sd_cpp_provider.wan_server_session():
                for short in batch.shorts:
                    if _is_duplicate_topic(short.topic, recent_topics):
                        logger.warning(f"Topic similarity alert against history: '{short.topic}'")
                    recent_topics.append(short.topic)

                    slug = re.sub(r"[^a-z0-9_]+", "_", short.topic.lower())[:32].strip("_") or f"short_{short.video_index}"
                    video_dir = Path(
                        file_security.resolve_path_within_directory(
                            str(DAILY_BATCHES_DIR),
                            str(batch_dir / f"short_{short.video_index:02d}_{slug}"),
                            require_file=False,
                        )
                    )
                    video_dir.mkdir(parents=True, exist_ok=True)

                    if dry_run:
                        effective_mode = hybrid_visual.resolve_visual_mode()
                        planned_ai = effective_mode != "nasa_only" and short.visual_source_mix != "nasa_only"
                        item_dict = short.model_dump()
                        item_dict["contains_synthetic_media"] = compute_contains_synthetic_media(
                            visual_style=short.visual_style,
                            style_bible=short.style_bible,
                            used_ai_visuals=planned_ai,
                        )
                        item_dict["visual_provider"] = effective_mode
                        item_dict["output_mp4"] = str(video_dir / f"short_{short.video_index:02d}_final.mp4")
                        plan_items.append(item_dict)
                        continue

                    voice_wav = video_dir / "voiceover.wav"
                    sub_maker = voice.kokoro_tts(short.narration_script, voice_id, str(voice_wav))
                    if sub_maker is None or not voice_wav.exists():
                        raise RuntimeError(f"Kokoro TTS failed for Short #{short.video_index}")

                    import soundfile as sf

                    audio_data, sr = sf.read(str(voice_wav), dtype="float32")
                    duration_sec = float(len(audio_data) / sr)

                    ass_path = build_whisper_ass_captions(
                        whisper_model,
                        voice_wav,
                        video_dir / "captions.ass",
                        video_dir,
                        script_text=short.narration_script,
                    )
                    vis_result = hybrid_visual.download_visual_materials(
                        task_id=f"{today_str}-{short.video_index}",
                        search_terms=short.nasa_search_queries,
                        output_dir=str(video_dir),
                        audio_duration=duration_sec,
                        max_clip_duration=5,
                        scene_prompts=short.scene_image_prompts,
                        visual_style=short.visual_style,
                        style_bible=short.style_bible,
                        base_seed=42000 + short.seed_offset,
                        camera_shake=(short.sfx_mood in ("explosion", "riser")),
                        prefer_ai_only=(short.genre == "Hard Sci-Fi" or short.visual_source_mix == "ai_heavy_anime"),
                        topic=short.topic,
                    )
                    clip_paths = [Path(c) for c in vis_result.clip_paths]
                    sfx_path = resolve_sfx_bed(short.sfx_mood, video_dir)
                    out_mp4 = render_short_mp4(
                        clip_paths=clip_paths,
                        voice_path=voice_wav,
                        sfx_path=sfx_path,
                        ass_path=ass_path,
                        duration_sec=duration_sec,
                        video_dir=video_dir,
                        out_name=f"short_{short.video_index:02d}_final.mp4",
                    )
                    item_dict = short.model_dump()
                    item_dict["contains_synthetic_media"] = compute_contains_synthetic_media(
                        visual_style=short.visual_style,
                        style_bible=short.style_bible,
                        used_ai_visuals=vis_result.used_ai_visuals,
                    )
                    item_dict["visual_provider"] = vis_result.provider_used
                    item_dict["ai_scene_count"] = len(vis_result.ai_clip_paths)
                    item_dict["nasa_clip_count"] = len(vis_result.nasa_clip_paths)
                    item_dict["output_mp4"] = str(out_mp4)
                    plan_items.append(item_dict)
        finally:
            # Unload all GPU diffusion weights & clear CUDA caches before exiting so other GPU workloads get 100% VRAM.
            whisper_model = None
            sd_cpp_provider.release_gpu_memory()

    plan_path = batch_dir / "batch_plan.json"
    plan_path.write_text(json.dumps({"date_utc": today_str, "shorts": plan_items}, indent=2), encoding="utf-8")

    if not dry_run:
        # Pre-upload quality audit
        pre_results = video_analyzer.analyze_batch_directory(batch_dir, state_dir=STATE_DIR)
        min_pub_score = int(os.getenv("PUBLISH_MIN_SCORE", "0") or 0)
        to_upload = []
        for idx, item in enumerate(plan_items):
            res = pre_results[idx] if idx < len(pre_results) else None
            if res is not None:
                item["analysis_score"] = res.quality_score
                item["analysis_verdict"] = res.verdict
                item["analysis_issues"] = res.issues
            if min_pub_score > 0 and res is not None and res.quality_score < min_pub_score:
                logger.warning(f"Skipping upload of '{item['title']}' (score {res.quality_score} < PUBLISH_MIN_SCORE={min_pub_score})")
                continue
            to_upload.append(item)

        youtube_uploader.upload_daily_batch(
            batch_items=to_upload,
            state_dir=STATE_DIR,
            start_offset_hours=start_offset_hours,
        )
        plan_path.write_text(json.dumps({"date_utc": today_str, "shorts": plan_items}, indent=2), encoding="utf-8")
        # Post-upload audit (saves analysis_report.json with final YouTube IDs and flags AI slop)
        video_analyzer.analyze_batch_directory(batch_dir, state_dir=STATE_DIR)

    for short in batch.shorts:
        history.append({"date": today_str, "topic": short.topic, "genre": short.genre})
    save_topic_history(history_path, history)

    return plan_path


def _latest_completed_batch_date() -> dt.date | None:
    """Determine the latest completed YYYY-MM-DD date from topic history and DAILY_BATCHES_DIR."""
    candidates: list[dt.date] = []
    for entry in load_topic_history(STATE_DIR / "topic_history.json"):
        raw = str(entry.get("date", "") or "").strip()
        try:
            candidates.append(dt.date.fromisoformat(raw))
        except ValueError:
            pass
    if DAILY_BATCHES_DIR.exists():
        for child in DAILY_BATCHES_DIR.iterdir():
            if child.is_dir() and (child / "batch_plan.json").exists():
                try:
                    candidates.append(dt.date.fromisoformat(child.name))
                except ValueError:
                    pass
    return max(candidates) if candidates else None


def run_catchup_batches(dry_run: bool = False, max_days: int = 3) -> list[Path]:
    """Generate and schedule any missed daily batches using single-call LLM + shared NASA pool."""
    load_dotenv()
    DAILY_BATCHES_DIR.mkdir(parents=True, exist_ok=True)
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    today_date = dt.datetime.now(dt.timezone.utc).date()
    last_date = _latest_completed_batch_date()
    if last_date is None or last_date >= today_date:
        today_plan = DAILY_BATCHES_DIR / today_date.strftime("%Y-%m-%d") / "batch_plan.json"
        if last_date == today_date and today_plan.exists():
            logger.info(f"Catch-up: already completed batch for {today_date.isoformat()}.")
            return []
        dates_to_run = [today_date]
    else:
        delta = (today_date - last_date).days
        capped = min(delta, max(1, max_days))
        start_date = today_date - dt.timedelta(days=capped - 1)
        dates_to_run = [start_date + dt.timedelta(days=offset) for offset in range(capped)]

    pending_dates = [
        d.strftime("%Y-%m-%d")
        for d in dates_to_run
        if not (DAILY_BATCHES_DIR / d.strftime("%Y-%m-%d") / "batch_plan.json").exists()
    ]
    if not pending_dates:
        logger.info("Catch-up: all target dates already have batch_plan.json.")
        return []

    history = load_topic_history(STATE_DIR / "topic_history.json")
    recent_topics = [h.get("topic", "") for h in history if h.get("topic")]

    completed: list[Path] = []
    with nasa_provider.nasa_batch_session():
        apod_records = nasa_provider.fetch_nasa_apod_records(limit=5)
        pre_batches = generate_multi_day_catchup_batches(
            apod_records, recent_topics, day_count=len(pending_dates)
        )
        for idx, date_str in enumerate(pending_dates):
            offset_hours = 1 + (20 * len(completed))
            logger.info(f"Catch-up: running batch for {date_str} (publish offset +{offset_hours}h)...")
            completed.append(
                run_batch(
                    dry_run=dry_run,
                    target_date_str=date_str,
                    start_offset_hours=offset_hours,
                    pre_generated_batch=pre_batches[idx] if idx < len(pre_batches) else None,
                )
            )
    return completed


def main() -> int:
    parser = argparse.ArgumentParser(description="MoneyPrinterTurbo Hardened Space Shorts Batch Runner")
    parser.add_argument("--dry-run", action="store_true", help="Generate and save batch_plan.json without rendering or uploading")
    parser.add_argument(
        "--catchup",
        action="store_true",
        help="Generate missed daily batches since the last run in one shared session",
    )
    parser.add_argument(
        "--analyze",
        nargs="?",
        const="ALL",
        default=None,
        help="Analyze generated/uploaded batches for AI slop, freezes, and frame repetition (optionally pass YYYY-MM-DD)",
    )
    args = parser.parse_args()
    if args.analyze is not None:
        load_dotenv()
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        targets = (
            sorted(p for p in DAILY_BATCHES_DIR.iterdir() if p.is_dir() and not p.name.startswith("_"))
            if args.analyze == "ALL"
            else [DAILY_BATCHES_DIR / args.analyze]
        )
        for bdir in targets:
            if bdir.is_dir():
                video_analyzer.analyze_batch_directory(bdir, state_dir=STATE_DIR)
        return 0
    if args.catchup:
        plans = run_catchup_batches(dry_run=args.dry_run)
        logger.success(f"Catch-up Space Shorts batches complete -> {[str(p) for p in plans]}")
        return 0
    plan_path = run_batch(dry_run=args.dry_run)
    logger.success(f"Daily Space Shorts batch complete -> {plan_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
