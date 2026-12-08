"""
Hybrid Visual Engine for MoneyPrinterTurbo Space Shorts (Upgraded Patch 3).

Configurable VISUAL_MODE in .env:
- hybrid (default): Combines sd_cpp_local (or cloudflare_flux if no local .gguf
  weight is present yet) with real NASA public-domain footage.
- local_only: 100% offline visual generation (sd_cpp_local + local cached assets).
- nasa_only: Public-domain NASA footage only (fastest CPU run).
- Also supports explicit providers: sd_cpp_local, cloudflare_flux, nasa, and
  disabled-by-default nano_banana_paid (gemini-nano-banana-2.1).
"""

from __future__ import annotations

import base64
import io
import math
import os
import re
import subprocess
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger
from PIL import Image, ImageOps, UnidentifiedImageError

from app.models.schema import ImageMotion
from app.services import nasa_provider, sd_cpp_provider, video
from app.utils import file_security, utils
from app.utils.logging_utils import redact_secrets

CLOUDFLARE_FLUX_MODEL = "@cf/black-forest-labs/flux-1-schnell"
CLOUDFLARE_ENDPOINT_TEMPLATE = (
    f"https://api.cloudflare.com/client/v4/accounts/{{account_id}}/ai/run/{CLOUDFLARE_FLUX_MODEL}"
)
_ACCOUNT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")

SUPPORTED_VISUAL_MODES = frozenset(
    {
        "hybrid",
        "ai_first",
        "local_only",
        "nasa_only",
        "sd_cpp_local",
        "cloudflare_flux",
        "nasa",
        "nano_banana_paid",
    }
)
MAX_IMAGE_BYTES = 25 * 1024 * 1024
MAX_IMAGE_PIXELS = 50_000_000


@dataclass
class VisualBatchResult:
    """Clips produced for a Short alongside provenance metadata for AI disclosure."""

    clip_paths: list[str] = field(default_factory=list)
    ai_clip_paths: list[str] = field(default_factory=list)
    nasa_clip_paths: list[str] = field(default_factory=list)
    provider_used: str = "nasa"

    @property
    def used_ai_visuals(self) -> bool:
        return len(self.ai_clip_paths) > 0


def resolve_visual_mode(explicit_mode: str | None = None) -> str:
    """Resolve effective visual mode from explicit source, VISUAL_MODE env, or default 'hybrid'."""
    candidate = (
        (explicit_mode or "").strip().lower()
        or os.getenv("VISUAL_MODE", "").strip().lower()
        or "hybrid"
    )
    if candidate == "nasa":
        return "nasa_only"
    return candidate if candidate in SUPPORTED_VISUAL_MODES else "hybrid"


def build_styled_scene_prompt(
    scene_prompt: str,
    visual_style: str = "Photorealistic IMAX Deep Space VFX",
    style_bible: str = "",
) -> str:
    """Combine style_bible (fixed lighting/lens/palette) with scene action once without truncation bloat."""
    cleaned_scene = re.sub(r"\s+", " ", scene_prompt).strip()
    cleaned_bible = re.sub(r"\s+", " ", style_bible).strip()
    if cleaned_bible and cleaned_bible.lower() in cleaned_scene.lower():
        base = cleaned_scene
    elif cleaned_bible:
        base = f"{cleaned_bible} | {cleaned_scene}"
    elif "3d anime" in visual_style.lower() or "cel-shaded" in visual_style.lower():
        base = (
            f"High-Budget 3D Anime UE5 Cel-Shaded PBR | {cleaned_scene} | "
            "Fixed 50mm virtual lens, Lumen volumetric lighting, deep cosmic palette"
        )
    else:
        base = (
            f"Photorealistic IMAX Deep Space VFX | {cleaned_scene} | "
            "35mm anamorphic IMAX lens, crisp astronomical lighting, physically accurate detail"
        )
    return f"{base}, vertical 9:16 portrait composition, no text, no watermarks"


def _cloudflare_credentials() -> tuple[str, str]:
    return (
        os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip(),
        os.getenv("CLOUDFLARE_API_TOKEN", "").strip(),
    )


def is_cloudflare_configured() -> bool:
    account_id, api_token = _cloudflare_credentials()
    return bool(
        account_id
        and api_token
        and not account_id.startswith("your_")
        and not api_token.startswith("your_")
        and _ACCOUNT_ID_RE.match(account_id)
    )


def _decode_image_from_response_json(payload: Any) -> bytes:
    """Extract image bytes from OpenAI-compatible or Cloudflare Workers AI JSON payload."""
    if not isinstance(payload, dict):
        raise ValueError("Invalid JSON response from image API")

    data = payload.get("data")
    if isinstance(data, list) and data and isinstance(data[0], dict):
        entry = data[0]
        if isinstance(entry.get("b64_json"), str) and entry["b64_json"]:
            raw = base64.b64decode(entry["b64_json"])
            if len(raw) > MAX_IMAGE_BYTES:
                raise ValueError("Generated image exceeds 25 MB limit")
            return raw
        if isinstance(entry.get("url"), str) and entry["url"]:
            dl_resp = nasa_provider.safe_nasa_get(entry["url"], stream=False)
            try:
                if len(dl_resp.content) > MAX_IMAGE_BYTES:
                    raise ValueError("Downloaded generated image exceeds 25 MB limit")
                return dl_resp.content
            finally:
                dl_resp.close()

    result = payload.get("result")
    if isinstance(result, dict) and isinstance(result.get("image"), str) and result["image"]:
        raw = base64.b64decode(result["image"])
        if len(raw) > MAX_IMAGE_BYTES:
            raise ValueError("Generated image exceeds 25 MB limit")
        return raw

    raise ValueError("Image response contained neither data[0] nor result.image")


def generate_cloudflare_flux_image(prompt: str, seed: int | None = None) -> bytes:
    """Generate a single 9:16 scene image using Cloudflare Workers AI free-tier Flux-1-Schnell."""
    account_id, api_token = _cloudflare_credentials()
    if not _ACCOUNT_ID_RE.match(account_id):
        raise ValueError("Invalid CLOUDFLARE_ACCOUNT_ID format.")
    if not api_token:
        raise ValueError("CLOUDFLARE_API_TOKEN is missing.")

    endpoint = nasa_provider.validate_nasa_url(
        CLOUDFLARE_ENDPOINT_TEMPLATE.format(account_id=account_id)
    )
    payload: dict[str, Any] = {
        "prompt": prompt,
        "steps": 4,
    }

    resp = nasa_provider.safe_visual_request(
        "POST",
        endpoint,
        json_payload=payload,
        headers={"Authorization": f"Bearer {api_token}", "Content-Type": "application/json"},
        timeout=(15, 90),
    )
    try:
        ctype = str(resp.headers.get("Content-Type", "") or "").lower() if hasattr(resp, "headers") else ""
        if ctype.startswith("image/"):
            if len(resp.content) > MAX_IMAGE_BYTES:
                raise ValueError("Generated image exceeds 25 MB limit")
            return resp.content
        return _decode_image_from_response_json(resp.json())
    finally:
        resp.close()


def generate_nano_banana_paid_image(prompt: str) -> bytes | None:
    """
    Disabled-by-default paid Gemini Batch API provider (gemini-nano-banana-2.1).
    Only runs when ENABLE_NANO_BANANA_PAID=true and GEMINI_API_KEY is configured.
    """
    if os.getenv("ENABLE_NANO_BANANA_PAID", "false").strip().lower() != "true":
        return None

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key.startswith("your_"):
        raise RuntimeError("ENABLE_NANO_BANANA_PAID=true requires a paid GEMINI_API_KEY.")

    from google import genai
    from google.genai import types

    model_name = (
        os.getenv("NANO_BANANA_MODEL", "gemini-nano-banana-2.1").strip()
        or "gemini-nano-banana-2.1"
    )
    client = genai.Client(api_key=api_key)
    response = client.models.generate_images(
        model=model_name,
        prompt=prompt,
        config=types.GenerateImagesConfig(number_of_images=1, aspect_ratio="9:16"),
    )
    generated = getattr(response, "generated_images", None) or []
    if not generated or not getattr(generated[0], "image", None):
        raise RuntimeError("Nano Banana returned no image bytes")
    return generated[0].image.image_bytes


def _fit_and_save_portrait_png(image_bytes: bytes, dest_png: Path, allowed_root: Path) -> Path:
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Image payload exceeds 25 MB cap")

    safe_dest = Path(
        file_security.resolve_path_within_directory(
            str(allowed_root), str(dest_png), require_file=False
        )
    )
    safe_dest.parent.mkdir(parents=True, exist_ok=True)

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            if img.width * img.height > MAX_IMAGE_PIXELS:
                raise ValueError("Image pixel count exceeds 50M cap")
            portrait = ImageOps.fit(img.convert("RGB"), (1080, 1920), method=Image.Resampling.LANCZOS)
            portrait.save(safe_dest, format="PNG")
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError(f"Decoded invalid image bytes: {exc}") from exc
    return safe_dest


def animate_scene_image(
    image_bytes: bytes,
    dest_mp4: Path,
    allowed_root: Path,
    clip_duration: int = 5,
    camera_shake: bool = False,
    motion_index: int = 0,
) -> Path:
    """Animate a 9:16 AI image with varied 60fps Ken Burns camera trajectories + optional shake."""
    safe_mp4 = Path(
        file_security.resolve_path_within_directory(
            str(allowed_root), str(dest_mp4), require_file=False
        )
    )
    fitted_png = _fit_and_save_portrait_png(image_bytes, safe_mp4.with_suffix(".png"), allowed_root)

    dur = max(3, min(int(clip_duration), 8))
    vf = sd_cpp_provider.build_smooth_ken_burns_vf(
        dur, motion_index=motion_index, camera_shake=camera_shake
    )
    try:
        sd_cpp_provider.run_ffmpeg_with_nvenc_fallback(
            input_args=["-loop", "1", "-i", fitted_png.name],
            vf_or_filter=["-vf", vf],
            output_args=["-t", f"{dur:.2f}", "-r", "60", "-an", safe_mp4.name],
            cwd=safe_mp4.parent,
            timeout=150,
        )
        return safe_mp4
    finally:
        fitted_png.unlink(missing_ok=True)


def _save_wan_init_png(image_bytes: bytes, dest_png: Path, allowed_root: Path) -> Path:
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Image payload exceeds 25 MB cap")
    safe_dest = Path(
        file_security.resolve_path_within_directory(
            str(allowed_root), str(dest_png), require_file=False
        )
    )
    safe_dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            if img.width * img.height > MAX_IMAGE_PIXELS:
                raise ValueError("Image pixel count exceeds 50M cap")
            fitted = ImageOps.fit(img.convert("RGB"), (480, 832), method=Image.Resampling.LANCZOS)
            fitted.save(safe_dest, format="PNG")
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError(f"Decoded invalid image bytes: {exc}") from exc
    return safe_dest


def _generate_cloud_scene_clips(
    *,
    prompts: list[str],
    backend: str,
    out_root: Path,
    clip_duration: int,
    base_seed: int,
    camera_shake: bool,
    use_wan_i2v: bool = False,
) -> list[str]:
    ai_clips: list[str] = []
    target_prompts = prompts[:10]
    wan_budget = max(0, min(10, int(os.getenv("SD_CPP_WAN_CLIPS_PER_SHORT", "2")))) if use_wan_i2v else 0
    hero_slots = sd_cpp_provider._select_hero_indices(len(target_prompts), wan_budget) if wan_budget else set()
    for idx, styled_prompt in enumerate(target_prompts, start=1):
        try:
            if backend == "cloudflare_flux":
                try:
                    img_bytes = generate_cloudflare_flux_image(styled_prompt, seed=base_seed + idx)
                except Exception as cf_exc:
                    if sd_cpp_provider.resolve_preset_model_path("flux_image") is None:
                        raise
                    logger.warning(
                        redact_secrets(f"Cloudflare FLUX scene {idx} unavailable ({cf_exc}); using local FLUX GPU keyframe.")
                    )
                    kf_tmp = out_root / f"local_flux_{idx:02d}_{uuid.uuid4().hex[:6]}.png"
                    try:
                        sd_cpp_provider.generate_image_keyframe_with_sd_cpp(
                            prompt=styled_prompt,
                            dest_png=kf_tmp,
                            allowed_root=out_root,
                            seed=base_seed + idx,
                        )
                        img_bytes = kf_tmp.read_bytes()
                    finally:
                        kf_tmp.unlink(missing_ok=True)
            elif backend == "nano_banana_paid":
                img_bytes = generate_nano_banana_paid_image(styled_prompt)
                if img_bytes is None:
                    break
            else:
                break

            dest_mp4 = out_root / f"ai_{backend}_{idx:02d}_{uuid.uuid4().hex[:6]}.mp4"
            if idx in hero_slots:
                init_png = out_root / f"wan_kf_{idx:02d}_{uuid.uuid4().hex[:6]}.png"
                try:
                    safe_kf = _save_wan_init_png(img_bytes, init_png, out_root)
                    motion_prompt = (
                        "smooth cinematic space camera drift, subtle glowing nebula motion, "
                        "gentle lens flare parallax, steady orbital movement, ultra detailed"
                    )
                    rendered = sd_cpp_provider.generate_wan_video_with_sd_cpp(
                        prompt=f"{motion_prompt}, {styled_prompt[:220]}",
                        dest_mp4=dest_mp4,
                        allowed_root=out_root,
                        clip_duration=float(clip_duration),
                        seed=base_seed + idx,
                        init_image_path=safe_kf,
                    )
                    ai_clips.append(str(rendered))
                    continue
                except Exception as wan_exc:
                    logger.warning(
                        redact_secrets(f"Wan2.2 I2V scene {idx} fallback to 60fps Ken Burns: {wan_exc}")
                    )
                finally:
                    init_png.unlink(missing_ok=True)

            rendered = animate_scene_image(
                img_bytes,
                dest_mp4=dest_mp4,
                allowed_root=out_root,
                clip_duration=clip_duration,
                camera_shake=camera_shake,
                motion_index=idx - 1,
            )
            ai_clips.append(str(rendered))
        except Exception as exc:
            logger.warning(
                redact_secrets(f"AI scene {idx} ({backend}) failed, continuing cleanly: {exc}")
            )
    return ai_clips


def _load_cached_local_clips(out_root: Path) -> list[str]:
    """Use any pre-cached local MP4 clips inside /MoneyPrinterTurbo/storage/local_cache."""
    cache_dir = Path(os.getenv("LOCAL_CACHE_CLIPS_DIR", "/MoneyPrinterTurbo/storage/local_cache"))
    if not cache_dir.exists() or not cache_dir.is_dir():
        return []
    clips: list[str] = []
    for src in sorted(cache_dir.glob("*.mp4"))[:6]:
        dst = out_root / f"cached_{src.name}"
        dst.write_bytes(src.read_bytes())
        clips.append(str(dst))
    return clips


def _interleave_clips(ai_clips: list[str], nasa_clips: list[str]) -> list[str]:
    merged: list[str] = []
    max_len = max(len(ai_clips), len(nasa_clips))
    for i in range(max_len):
        if i < len(ai_clips):
            merged.append(ai_clips[i])
        if i < len(nasa_clips):
            merged.append(nasa_clips[i])
    return merged


def download_visual_materials(
    *,
    task_id: str,
    search_terms: list[str],
    output_dir: str,
    audio_duration: float = 80.0,
    max_clip_duration: int = 5,
    visual_mode: str | None = None,
    scene_prompts: list[str] | None = None,
    visual_style: str = "Photorealistic IMAX Deep Space VFX",
    style_bible: str = "",
    base_seed: int = 42000,
    camera_shake: bool = False,
    prefer_ai_only: bool = False,
    topic: str = "",
) -> VisualBatchResult:
    """
    Orchestrate visuals for VISUAL_MODE across full audio duration (targeting ~80s without frozen tails):
    - hybrid (default): distinct AI scenes (sd_cpp_local or cloudflare_flux/Wan2.2) + topic-matched NASA clips
    - ai_first: custom AI scenes first + NASA fill for remaining runtime beats
    - local_only: 100% offline (sd_cpp_local + cached local assets)
    - nasa_only: public-domain NASA footage only
    """
    mode = resolve_visual_mode(visual_mode)
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    raw_prompts = [p for p in (scene_prompts or []) if isinstance(p, str) and p.strip()]
    if not raw_prompts:
        raw_prompts = [str(t) for t in search_terms[:8]] or ["deep space nebula cosmic evolution"]

    styled_prompts = [
        build_styled_scene_prompt(p, visual_style=visual_style, style_bible=style_bible)
        for p in raw_prompts[:10]
    ]
    clip_sec = max(4, min(int(max_clip_duration), 6))
    needed_total = max(6, math.ceil((float(audio_duration or 45.0) + 1.5) / max(3.5, clip_sec - 0.30)))

    if mode == "nano_banana_paid" and os.getenv("ENABLE_NANO_BANANA_PAID", "false").strip().lower() != "true":
        logger.info("nano_banana_paid is paid-only and disabled by default; falling back to NASA footage.")
        mode = "nasa_only"

    sd_ready = sd_cpp_provider.is_sd_cpp_available()
    ai_backend: str | None = None

    if mode == "sd_cpp_local":
        if sd_ready:
            ai_backend = "sd_cpp_local"
        else:
            logger.info("sd_cpp_local: no local .gguf/.safetensors weight in models/; falling back to NASA footage.")
    elif mode == "local_only":
        ai_backend = "sd_cpp_local" if sd_ready else None
        if ai_backend is None:
            logger.info("local_only: no .gguf/.safetensors weights mounted; checking local cached clips.")
    elif mode == "cloudflare_flux":
        ai_backend = "cloudflare_flux" if is_cloudflare_configured() else None
        if ai_backend is None:
            logger.warning("cloudflare_flux configured without CLOUDFLARE_ACCOUNT_ID/TOKEN; falling back to NASA.")
    elif mode == "nano_banana_paid":
        ai_backend = "nano_banana_paid"
    wan_ready = hasattr(sd_cpp_provider, "is_wan_video_available") and sd_cpp_provider.is_wan_video_available()
    if mode in ("hybrid", "ai_first") and wan_ready and is_cloudflare_configured():
        # Fast Cloudflare FLUX keyframes -> local RTX 5070 Wan2.2 I2V (avoids swapping FLUX/Wan in VRAM)
        ai_backend = "cloudflare_flux"
    elif mode in ("hybrid", "ai_first"):
        if sd_ready:
            ai_backend = "sd_cpp_local"
        elif is_cloudflare_configured():
            ai_backend = "cloudflare_flux"
        else:
            logger.info(f"{mode} mode: no complete local weights or Cloudflare token set; falling back cleanly to NASA footage.")

    ai_clips: list[str] = []
    if ai_backend == "sd_cpp_local":
        ai_clips = sd_cpp_provider.download_sd_cpp_videos(
            task_id=task_id,
            prompts=styled_prompts,
            output_dir=str(out_root),
            clip_duration=clip_sec,
            base_seed=base_seed,
            camera_shake=camera_shake,
        )
        if not ai_clips and mode in ("hybrid", "ai_first") and is_cloudflare_configured():
            logger.info(
                "sd_cpp_local produced 0 clips; falling back automatically to cloudflare_flux animated scenes."
            )
            ai_backend = "cloudflare_flux"
            ai_clips = _generate_cloud_scene_clips(
                prompts=styled_prompts,
                backend=ai_backend,
                out_root=out_root,
                clip_duration=clip_sec,
                base_seed=base_seed,
                camera_shake=camera_shake,
                use_wan_i2v=wan_ready,
            )
    elif ai_backend in ("cloudflare_flux", "nano_banana_paid"):
        use_i2v = wan_ready and ai_backend == "cloudflare_flux"
        ai_clips = _generate_cloud_scene_clips(
            prompts=styled_prompts,
            backend=ai_backend,
            out_root=out_root,
            clip_duration=clip_sec,
            base_seed=base_seed,
            camera_shake=camera_shake,
            use_wan_i2v=use_i2v,
        )
        if use_i2v:
            ai_backend = "cloudflare_flux+wan2.2_i2v"
        if not ai_clips and mode in ("hybrid", "ai_first") and sd_ready:
            logger.info("Cloudflare keyframe path produced 0 clips; falling back to local sd_cpp_local.")
            ai_backend = "sd_cpp_local"
            ai_clips = sd_cpp_provider.download_sd_cpp_videos(
                task_id=task_id,
                prompts=styled_prompts,
                output_dir=str(out_root),
                clip_duration=clip_sec,
                base_seed=base_seed,
                camera_shake=camera_shake,
            )

    if mode == "local_only":
        cached = _load_cached_local_clips(out_root) if len(ai_clips) < needed_total else []
        merged = _interleave_clips(ai_clips, cached) if ai_clips and cached else (ai_clips or cached)
        label = "sd_cpp_local" if ai_clips else ("local_cache" if cached else "local_only_empty")
        return VisualBatchResult(
            clip_paths=merged,
            ai_clip_paths=ai_clips,
            nasa_clip_paths=[],
            provider_used=label,
        )

    remaining_for_duration = max(0, needed_total - len(ai_clips))
    if mode == "nasa_only":
        need_nasa = True
        nasa_needed = needed_total
    elif mode == "ai_first" or prefer_ai_only:
        need_nasa = remaining_for_duration > 0
        nasa_needed = max(2, remaining_for_duration) if remaining_for_duration > 0 else 0
    else:
        # Always include fresh topic-matched NASA footage to reach full 80s runtime without frozen tails
        need_nasa = True
        nasa_needed = max(4, remaining_for_duration)

    nasa_clips: list[str] = []
    if need_nasa:
        target_dur = float(nasa_needed * clip_sec) if ai_clips else float(audio_duration)
        nasa_clips = nasa_provider.download_nasa_videos(
            task_id=task_id,
            search_terms=search_terms,
            output_dir=str(out_root),
            audio_duration=target_dur,
            max_clip_duration=clip_sec,
            needed_clips=nasa_needed,
            topic=topic,
        )

    # Top up with distinct local FLUX camera-angle variants if NASA fell short of target runtime
    total_have = len(ai_clips) + len(nasa_clips)
    if total_have < needed_total and sd_cpp_provider.resolve_preset_model_path("flux_image") is not None and mode != "nasa_only":
        shortfall = needed_total - total_have
        extra_prompts = [
            f"{styled_prompts[i % len(styled_prompts)]}, alternate telephoto angle, deep space motion"
            for i in range(shortfall)
        ]
        for j, extra_p in enumerate(extra_prompts, start=len(ai_clips) + 1):
            try:
                extra_mp4 = out_root / f"ai_fill_{j:02d}_{uuid.uuid4().hex[:6]}.mp4"
                rendered = sd_cpp_provider.generate_scene_with_sd_cpp(
                    prompt=extra_p,
                    dest_mp4=extra_mp4,
                    allowed_root=out_root,
                    clip_duration=clip_sec,
                    seed=base_seed + 900 + j,
                    camera_shake=camera_shake,
                    motion_index=j - 1,
                    prefer_wan=False,
                )
                ai_clips.append(str(rendered))
            except Exception as exc:
                logger.warning(redact_secrets(f"Visual fill scene {j} skipped: {exc}"))
                break

    merged = _interleave_clips(ai_clips, nasa_clips) if ai_clips and nasa_clips else (ai_clips or nasa_clips)
    merged = merged[:needed_total] if len(merged) > needed_total else merged
    provider_label = (
        f"hybrid:{ai_backend}+nasa"
        if ai_clips and nasa_clips
        else (ai_backend if ai_clips else "nasa")
    )
    return VisualBatchResult(
        clip_paths=merged,
        ai_clip_paths=ai_clips,
        nasa_clip_paths=nasa_clips,
        provider_used=provider_label,
    )
