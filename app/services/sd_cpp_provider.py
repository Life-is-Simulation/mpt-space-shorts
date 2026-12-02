"""
Unified Offline Visual Engine powered by leejet/stable-diffusion.cpp (MIT License).

Security & Monetization Guarantees:
- Invokes compiled `sd-cli` strictly via subprocess.run([...], shell=False) with
  sanitized prompt/CLI arguments and bounded timeouts.
- Enforces strict weight allowlist: every model/VAE/encoder path must resolve inside
  /MoneyPrinterTurbo/models and end strictly with .gguf or .safetensors.
  Hard-rejects legacy pickle/PyTorch checkpoint extensions (.ckpt, .pt, .pth, .pkl).
- Presets:
  * Image Mode (CPU / 4-6 GB VRAM): FLUX.1-schnell Q4_0 .gguf (Apache-2.0)
  * Video Mode (Optional 8+ GB VRAM GPU): Wan2.1 / Wan2.2 .gguf/.safetensors (Apache-2.0)
"""

from __future__ import annotations

import atexit
import base64
from contextlib import contextmanager
import gc
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Literal

import requests
from loguru import logger

from app.utils import file_security, utils
from app.utils.logging_utils import redact_secrets

ALLOWED_MODEL_EXTENSIONS = frozenset({".gguf", ".safetensors"})
FORBIDDEN_MODEL_EXTENSIONS = frozenset({".ckpt", ".pt", ".pth", ".pkl", ".bin"})

MODEL_PRESETS: dict[str, dict] = {
    "flux_image": {
        "name": "FLUX.1-schnell (Q4_0 GGUF, Apache-2.0)",
        "mode": "img_gen",
        "candidates": (
            "flux1-schnell-q4_0.gguf",
            "flux1-schnell-Q4_0.gguf",
            "flux1-schnell.gguf",
        ),
        "width": 576,
        "height": 1024,
        "steps": 4,
        "cfg_scale": 1.0,
    },
    "wan_video": {
        "name": "Wan2.1 / Wan2.2 (GGUF/Safetensors, Apache-2.0)",
        "mode": "vid_gen",
        "candidates": (
            "wan2.2-t2v-q4_0.gguf",
            "wan2.1-t2v-q4_0.gguf",
            "wan2.1_t2v_1.3B_bf16.safetensors",
            "wan2.2_t2v.safetensors",
        ),
        "width": 480,
        "height": 832,
        "video_frames": 49,
        "steps": 20,
        "cfg_scale": 6.0,
    },
}

_PROMPT_UNSAFE_CHARS_RE = re.compile(r"[\x00-\x1f\x7f`$\\;|&<>]")


def get_models_root() -> Path:
    return Path(os.getenv("SD_MODELS_DIR", "/MoneyPrinterTurbo/models")).resolve()


def resolve_sd_cli_binary() -> str:
    env_bin = os.getenv("SD_CLI_BIN", "").strip()
    if env_bin and Path(env_bin).exists():
        return env_bin
    for candidate in ("/usr/local/bin/sd-cli", "/usr/local/bin/sd"):
        if Path(candidate).exists():
            return candidate
    found = shutil.which("sd-cli") or shutil.which("sd")
    if not found:
        raise FileNotFoundError("Compiled stable-diffusion.cpp binary (`sd-cli` / `sd`) not found.")
    return found


def sanitize_cli_prompt(prompt: str, max_len: int = 500) -> str:
    """Scrub control characters, shell metacharacters, and leading dashes from CLI prompts."""
    if not isinstance(prompt, str):
        raise ValueError("Prompt must be a string.")
    if "\x00" in prompt:
        raise ValueError("Prompt contains null byte.")
    cleaned = _PROMPT_UNSAFE_CHARS_RE.sub(" ", prompt)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = cleaned.lstrip("-").strip()
    if not cleaned:
        raise ValueError("Sanitized prompt cannot be empty.")
    return cleaned[:max_len]


def validate_sd_model_path(
    raw_path: str | Path,
    models_root: Path | None = None,
    *,
    must_exist: bool = False,
) -> Path:
    """
    Resolve model path inside /MoneyPrinterTurbo/models and enforce .gguf / .safetensors only.
    Hard-rejects .ckpt, .pt, .pth, .pkl, .bin, null bytes, and path traversal.
    """
    text = str(raw_path or "").strip()
    if not text or "\x00" in text:
        raise ValueError("Invalid or empty model weight path.")

    suffix = Path(text).suffix.lower()
    if suffix in FORBIDDEN_MODEL_EXTENSIONS:
        raise ValueError(
            f"Blocked unsafe checkpoint format '{suffix}' ({Path(text).name}). "
            "Only .gguf or .safetensors weights are permitted."
        )
    if suffix not in ALLOWED_MODEL_EXTENSIONS:
        raise ValueError(
            f"Unsupported model extension '{suffix}'. Only .gguf or .safetensors are allowed."
        )

    allowed_root = (models_root or get_models_root()).resolve()
    candidate = Path(text)
    if not candidate.is_absolute():
        candidate = allowed_root / candidate

    canonical = candidate.resolve()
    if not canonical.is_relative_to(allowed_root) or canonical == allowed_root:
        raise ValueError(
            f"Blocked model path escaping allowed root '{allowed_root}': {raw_path}"
        )

    if must_exist and not canonical.is_file():
        raise FileNotFoundError(f"Model weight not found inside {allowed_root}: {canonical.name}")

    return canonical


def resolve_preset_model_path(
    preset_key: Literal["flux_image", "wan_video"],
    models_root: Path | None = None,
) -> Path | None:
    """
    Locate and strictly validate the active preset model inside /MoneyPrinterTurbo/models.
    Raises ValueError immediately if an explicit env model uses a blocked extension or traversal.
    Returns None cleanly if no local weights have been mounted yet.
    """
    root = (models_root or get_models_root()).resolve()
    env_var = "SD_CPP_IMAGE_MODEL" if preset_key == "flux_image" else "SD_CPP_VIDEO_MODEL"
    explicit = os.getenv(env_var, "").strip()
    if explicit:
        validated = validate_sd_model_path(explicit, models_root=root, must_exist=False)
        return validated if validated.is_file() else None

    if not root.exists() or not root.is_dir():
        return None

    for candidate_name in MODEL_PRESETS[preset_key]["candidates"]:
        candidate = root / candidate_name
        if candidate.exists():
            validated = validate_sd_model_path(candidate, models_root=root, must_exist=True)
            return validated

    # Fallback: scan top-level models dir for any non-hidden .gguf/.safetensors file matching preset prefix
    prefix = "flux" if preset_key == "flux_image" else "wan"
    for p in sorted(root.iterdir()):
        if not p.is_file():
            continue
        if p.name.lower().startswith(prefix) and p.suffix.lower() in ALLOWED_MODEL_EXTENSIONS:
            return validate_sd_model_path(p, models_root=root, must_exist=True)
    return None


def _validated_optional_component(env_name: str, root: Path, candidates: tuple[str, ...] = ()) -> Path | None:
    val = os.getenv(env_name, "").strip()
    if val:
        return validate_sd_model_path(val, models_root=root, must_exist=True)
    if root.exists() and root.is_dir():
        for name in candidates:
            cand = root / name
            if cand.is_file():
                return validate_sd_model_path(cand, models_root=root, must_exist=True)
    return None


def is_sd_cpp_available(models_root: Path | None = None) -> bool:
    """Return True if compiled sd-cli exists and required preset + companion weights are mounted."""
    try:
        resolve_sd_cli_binary()
    except FileNotFoundError:
        return False
    root = (models_root or get_models_root()).resolve()
    video_enabled = os.getenv("SD_CPP_VIDEO_ENABLED", "false").strip().lower() == "true"
    if video_enabled and resolve_preset_model_path("wan_video", models_root=root) is not None:
        return True
    flux_path = resolve_preset_model_path("flux_image", models_root=root)
    if flux_path is None:
        return False
    if "flux" in flux_path.name.lower():
        allow_cpu_flux = os.getenv("SD_CPP_ALLOW_CPU_FLUX", "false").strip().lower() == "true"
        has_gpu = bool(shutil.which("nvidia-smi") or Path("/dev/nvidia0").exists())
        if not has_gpu and not allow_cpu_flux:
            return False
        has_vae = _validated_optional_component("SD_CPP_VAE", root, ("ae.safetensors",)) is not None
        has_t5 = _validated_optional_component(
            "SD_CPP_T5XXL",
            root,
            ("t5xxl_fp8_e4m3fn.safetensors", "t5xxl_fp16.safetensors", "t5xxl-q4_0.gguf"),
        ) is not None
        has_clip = _validated_optional_component("SD_CPP_CLIP_L", root, ("clip_l.safetensors",)) is not None
        return has_vae and has_t5 and has_clip
    return True


def is_wan_video_available(models_root: Path | None = None) -> bool:
    """Return True if Wan2.1/Wan2.2 weights are present inside models/."""
    root = (models_root or get_models_root()).resolve()
    video_enabled = os.getenv("SD_CPP_VIDEO_ENABLED", "false").strip().lower() == "true"
    if not video_enabled:
        return False
    return resolve_preset_model_path("wan_video", models_root=root) is not None


def resolve_wan_companions(wan_model: Path, models_root: Path | None = None) -> dict[str, Path]:
    """Locate optional validated companion VAE/T5 weights for Wan2.1/Wan2.2."""
    root = (models_root or get_models_root()).resolve()
    found: dict[str, Path] = {}
    vae = _validated_optional_component("SD_CPP_WAN_VAE", root, ("wan_2.1_vae.safetensors", "wan2.1_vae.safetensors"))
    if vae is not None:
        found["--vae"] = vae
    t5 = _validated_optional_component("SD_CPP_WAN_T5XXL", root, ("umt5-xxl-encoder-Q5_K_M.gguf", "umt5-xxl-encoder.gguf", "umt5_xxl_fp8_e4m3fn_scaled.safetensors"))
    if t5 is not None:
        found["--t5xxl"] = t5
    return found


def get_preferred_ffmpeg_vcodec() -> list[str]:
    """Return GPU h264_nvenc encoder flags when enabled, or libx264 fallback."""
    codec = os.getenv("FFMPEG_VIDEO_CODEC", "h264_nvenc").strip().lower()
    if codec == "h264_nvenc":
        return ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20", "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p"]


def run_ffmpeg_with_nvenc_fallback(
    *,
    input_args: list[str],
    vf_or_filter: list[str],
    output_args: list[str],
    cwd: Path,
    timeout: int = 240,
) -> None:
    """Run FFmpeg with shell=False using h264_nvenc first and falling back cleanly to libx264."""
    ffmpeg_bin = utils.get_ffmpeg_binary() or "ffmpeg"
    vcodec_args = get_preferred_ffmpeg_vcodec()
    cmd = [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error", *input_args, *vf_or_filter, *vcodec_args, *output_args]
    res = subprocess.run(cmd, cwd=str(cwd), shell=False, capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0 and "h264_nvenc" in vcodec_args:
        logger.warning(f"h264_nvenc unavailable ({res.stderr.strip()[:160]}); falling back to libx264.")
        cpu_vcodec = ["-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p"]
        cmd = [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error", *input_args, *vf_or_filter, *cpu_vcodec, *output_args]
        res = subprocess.run(cmd, cwd=str(cwd), shell=False, capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg failed ({res.returncode}): {res.stderr.strip()}")


_ACTIVE_SERVER_LOCK = threading.Lock()
_ACTIVE_WAN_SERVER: "BatchSdServerSession | None" = None


def resolve_sd_server_binary() -> str:
    """Locate compiled stable-diffusion.cpp HTTP server binary (`sd-server`)."""
    env_bin = os.getenv("SD_SERVER_BIN", "").strip()
    if env_bin and Path(env_bin).exists():
        return env_bin
    for candidate in ("/usr/local/bin/sd-server",):
        if Path(candidate).exists():
            return candidate
    found = shutil.which("sd-server")
    if not found:
        raise FileNotFoundError("Compiled stable-diffusion.cpp server (`sd-server`) not found.")
    return found


class BatchSdServerSession:
    """
    Ephemeral loopback-only `sd-server` process keeping GPU diffusion weights resident
    during a single batch and guaranteeing 100% GPU VRAM & RAM unload on exit.
    """

    def __init__(self, *, host: str = "127.0.0.1", port: int = 1235, models_root: Path | None = None) -> None:
        self.host = host
        self.port = int(port)
        self.base_url = f"http://{self.host}:{self.port}"
        self.models_root = (models_root or get_models_root()).resolve()
        self.output_tmp = Path("/tmp/sd_server_space_out")
        self._proc: subprocess.Popen | None = None

    def start(self) -> None:
        wan_model = resolve_preset_model_path("wan_video", models_root=self.models_root)
        if wan_model is None:
            raise FileNotFoundError(f"Wan2.2/Wan2.1 weight not found in {self.models_root}.")
        binary = resolve_sd_server_binary()
        self.output_tmp.mkdir(parents=True, exist_ok=True)
        cmd: list[str] = [
            binary,
            "--listen-ip", self.host,
            "--listen-port", str(self.port),
            "--model-dir", str(self.models_root),
            "--output-dir", str(self.output_tmp),
            "--no-media-view",
            "--diffusion-model", str(wan_model),
            "--offload-to-cpu",
            "--vae-tiling",
        ]
        for flag, comp_path in resolve_wan_companions(wan_model, self.models_root).items():
            cmd.extend([flag, str(comp_path)])
        logger.info(f"Starting ephemeral batch sd-server on 127.0.0.1:{self.port} (auto-unloads on batch end)...")
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(self.output_tmp),
            shell=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        atexit.register(self.shutdown)
        deadline = time.monotonic() + 45.0
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                err = (self._proc.stderr.read() if self._proc.stderr else "")[:300]
                self.shutdown()
                raise RuntimeError(redact_secrets(f"sd-server exited prematurely: {err}"))
            try:
                resp = requests.get(f"{self.base_url}/sdcpp/v1/models/status", timeout=2)
                resp.close()
                if resp.status_code == 200:
                    logger.success(f"Ephemeral sd-server ready on {self.base_url}")
                    return
            except requests.RequestException:
                pass
            time.sleep(0.5)
        self.shutdown()
        raise TimeoutError("Timed out waiting for ephemeral sd-server readiness.")

    def shutdown(self) -> None:
        global _ACTIVE_WAN_SERVER
        with _ACTIVE_SERVER_LOCK:
            if _ACTIVE_WAN_SERVER is self:
                _ACTIVE_WAN_SERVER = None
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.poll() is None:
                    logger.info("Unloading ephemeral sd-server (freeing 100% of GPU VRAM & RAM)...")
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=5)
            finally:
                if proc.stderr is not None:
                    try:
                        proc.stderr.close()
                    except OSError:
                        pass
                shutil.rmtree(self.output_tmp, ignore_errors=True)


@contextmanager
def wan_server_session(models_root: Path | None = None) -> Iterator[BatchSdServerSession | None]:
    """Keep Wan2.2 weights loaded for a batch and guarantee 100% VRAM unload in finally."""
    global _ACTIVE_WAN_SERVER
    use_server = os.getenv("SD_SERVER_BATCH_CACHE", "true").strip().lower() == "true"
    if not use_server or not is_wan_video_available(models_root=models_root):
        yield None
        return
    session = BatchSdServerSession(models_root=models_root)
    try:
        session.start()
        with _ACTIVE_SERVER_LOCK:
            _ACTIVE_WAN_SERVER = session
        yield session
    except Exception as exc:
        logger.warning(redact_secrets(f"Ephemeral sd-server unavailable ({exc}); using stateless sd-cli."))
        session.shutdown()
        yield None
    finally:
        session.shutdown()


def release_gpu_memory() -> None:
    """Explicitly shut down any active GPU server and clear CUDA/PyTorch caches after batch completion."""
    active: BatchSdServerSession | None
    with _ACTIVE_SERVER_LOCK:
        active = _ACTIVE_WAN_SERVER
    if active is not None:
        active.shutdown()
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def build_sd_cli_args(
    *,
    preset_key: Literal["flux_image", "wan_video"],
    model_path: Path,
    prompt: str,
    output_path: Path,
    allowed_output_root: Path,
    seed: int,
    models_root: Path | None = None,
) -> list[str]:
    """Construct validated, sanitized argument list for `sd-cli` (always shell=False)."""
    root = (models_root or get_models_root()).resolve()
    safe_model = validate_sd_model_path(model_path, models_root=root, must_exist=False)
    safe_out = Path(
        file_security.resolve_path_within_directory(
            str(allowed_output_root), str(output_path), require_file=False
        )
    )
    safe_prompt = sanitize_cli_prompt(prompt)
    binary = resolve_sd_cli_binary()
    preset = MODEL_PRESETS[preset_key]

    args: list[str] = [
        binary,
        "-M", preset["mode"],
        "--diffusion-model", str(safe_model),
        "-W", str(int(preset["width"])),
        "-H", str(int(preset["height"])),
        "--steps", str(int(preset["steps"])),
        "--cfg-scale", str(float(preset["cfg_scale"])),
        "--seed", str(max(0, int(seed))),
        "-p", safe_prompt,
        "-o", str(safe_out),
    ]

    if preset_key == "wan_video":
        args.extend(["--video-frames", str(int(preset["video_frames"]))])

    for flag, env_key, fallback_names in (
        ("--vae", "SD_CPP_VAE", ("ae.safetensors",)),
        ("--t5xxl", "SD_CPP_T5XXL", ("t5xxl_fp8_e4m3fn.safetensors", "t5xxl_fp16.safetensors", "t5xxl-q4_0.gguf")),
        ("--clip_l", "SD_CPP_CLIP_L", ("clip_l.safetensors",)),
    ):
        comp = _validated_optional_component(env_key, root, fallback_names)
        if comp is not None:
            args.extend([flag, str(comp)])

    threads = os.getenv("SD_CPP_THREADS", "").strip()
    if threads.isdigit() and 1 <= int(threads) <= 128:
        args.extend(["-t", threads])

    return args


def generate_scene_with_sd_cpp(
    *,
    prompt: str,
    dest_mp4: Path,
    allowed_root: Path,
    clip_duration: int = 5,
    seed: int = 42000,
    camera_shake: bool = False,
    models_root: Path | None = None,
) -> Path:
    """
    Render one vertical 1080x1920@30fps MP4 clip locally via stable-diffusion.cpp.
    Uses Wan2.1/2.2 native video preset if SD_CPP_VIDEO_ENABLED=true and weight exists;
    otherwise generates a FLUX.1-schnell keyframe PNG and animates via FFmpeg Ken Burns/shake.
    """
    root = (models_root or get_models_root()).resolve()
    safe_mp4 = Path(
        file_security.resolve_path_within_directory(
            str(allowed_root), str(dest_mp4), require_file=False
        )
    )
    safe_mp4.parent.mkdir(parents=True, exist_ok=True)

    video_enabled = os.getenv("SD_CPP_VIDEO_ENABLED", "false").strip().lower() == "true"
    wan_model = resolve_preset_model_path("wan_video", models_root=root) if video_enabled else None
    preset_key: Literal["flux_image", "wan_video"] = "wan_video" if wan_model is not None else "flux_image"
    chosen_model = wan_model or resolve_preset_model_path("flux_image", models_root=root)
    if chosen_model is None:
        raise FileNotFoundError(f"No validated .gguf or .safetensors preset weights found in {root}.")

    timeout_sec = max(30, min(900, int(os.getenv("SD_CPP_TIMEOUT_SECONDS", "240"))))
    raw_output = safe_mp4.with_suffix(".avi" if preset_key == "wan_video" else ".png")

    cli_args = build_sd_cli_args(
        preset_key=preset_key,
        model_path=chosen_model,
        prompt=prompt,
        output_path=raw_output,
        allowed_output_root=allowed_root,
        seed=seed,
        models_root=root,
    )

    try:
        res = subprocess.run(
            cli_args,
            cwd=str(safe_mp4.parent),
            shell=False,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        if res.returncode != 0:
            raise RuntimeError(redact_secrets(f"sd-cli failed ({res.returncode}): {res.stderr.strip()[:400]}"))
        if not raw_output.exists():
            raise RuntimeError(f"sd-cli finished without producing expected output: {raw_output.name}")

        ffmpeg_bin = utils.get_ffmpeg_binary() or "ffmpeg"
        if preset_key == "flux_image":
            frames = max(60, int(clip_duration) * 30)
            shake_expr = (
                "scale=1120:1992,crop=1080:1920:x='20+6*sin(t*4.5)':y='36+6*cos(t*3.7)',"
                if camera_shake
                else "scale=1080:1920,"
            )
            vf = (
                "scale=1280:2276:force_original_aspect_ratio=increase,crop=1280:2276,"
                f"zoompan=z='min(zoom+0.0014,1.18)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s=1080x1920:fps=30,"
                f"{shake_expr}setsar=1"
            )
            ff_cmd = [
                ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
                "-loop", "1", "-i", raw_output.name,
                "-vf", vf,
                "-t", f"{float(clip_duration):.2f}",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an",
                safe_mp4.name,
            ]
        else:
            ff_cmd = [
                ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
                "-stream_loop", "-1", "-i", raw_output.name,
                "-t", f"{float(clip_duration):.2f}",
                "-vf", "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,fps=30,setsar=1",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an",
                safe_mp4.name,
            ]

        conv = subprocess.run(
            ff_cmd,
            cwd=str(safe_mp4.parent),
            shell=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if conv.returncode != 0:
            raise RuntimeError(f"FFmpeg normalization of sd-cli output failed: {conv.stderr.strip()}")
        return safe_mp4
    finally:
        if raw_output.exists():
            raw_output.unlink(missing_ok=True)


def download_sd_cpp_videos(
    *,
    task_id: str,
    prompts: list[str],
    output_dir: str,
    clip_duration: int = 5,
    base_seed: int = 42000,
    camera_shake: bool = False,
    models_root: Path | None = None,
) -> list[str]:
    """Generate vertical 1080x1920 clips via stable-diffusion.cpp if validated weights exist."""
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    clips: list[str] = []

    for idx, raw_prompt in enumerate(prompts[:6], start=1):
        dest_mp4 = out_root / f"sdcpp_{idx:02d}.mp4"
        try:
            rendered = generate_scene_with_sd_cpp(
                prompt=raw_prompt,
                dest_mp4=dest_mp4,
                allowed_root=out_root,
                clip_duration=clip_duration,
                seed=int(base_seed) + idx,
                camera_shake=camera_shake,
                models_root=models_root,
            )
            clips.append(str(rendered))
        except Exception as exc:
            logger.warning(redact_secrets(f"sd_cpp_local scene {idx} skipped: {exc}"))
    return clips
