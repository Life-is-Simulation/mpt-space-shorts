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

DEFAULT_WAN_NEGATIVE_PROMPT = (
    "static frame, frozen, blurry, low quality, jpeg artifacts, watermark, text, "
    "subtitle, logo, deformed geometry, oversaturated, morphing artifacts, browser UI, screenshot"
)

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
        "name": "Wan2.2 / Wan2.1 (GGUF/Safetensors, Apache-2.0)",
        "mode": "vid_gen",
        "candidates": (
            "Wan2.2-TI2V-5B-Q4_K_M.gguf",
            "Wan2.2-TI2V-5B-Q4_0.gguf",
            "wan2.2-t2v-q4_0.gguf",
            "wan2.1-t2v-q4_0.gguf",
            "wan2.1_t2v_1.3B_bf16.safetensors",
            "wan2.2_t2v.safetensors",
        ),
        "width": 480,
        "height": 832,
        "video_frames": 33,
        "steps": 14,
        "cfg_scale": 5.0,
        "flow_shift": 3.0,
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
        validated = validate_sd_model_path(val, models_root=root, must_exist=False)
        if validated.is_file():
            return validated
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


def resolve_flux_companions(models_root: Path | None = None) -> dict[str, Path]:
    """Locate optional validated companion VAE/T5/CLIP weights for FLUX.1."""
    root = (models_root or get_models_root()).resolve()
    found: dict[str, Path] = {}
    vae = _validated_optional_component("SD_CPP_VAE", root, ("ae.safetensors",))
    if vae is not None:
        found["--vae"] = vae
    clip_l = _validated_optional_component("SD_CPP_CLIP_L", root, ("clip_l.safetensors",))
    if clip_l is not None:
        found["--clip_l"] = clip_l
    t5 = _validated_optional_component(
        "SD_CPP_T5XXL",
        root,
        ("t5xxl_fp8_e4m3fn.safetensors", "t5xxl_fp16.safetensors", "t5xxl-q4_0.gguf"),
    )
    if t5 is not None:
        found["--t5xxl"] = t5
    return found


def resolve_wan_companions(wan_model: Path, models_root: Path | None = None) -> dict[str, Path]:
    """Locate optional validated companion VAE/umt5-xxl weights for Wan2.1/Wan2.2."""
    root = (models_root or get_models_root()).resolve()
    found: dict[str, Path] = {}
    is_ti2v_5b = "ti2v" in wan_model.name.lower() or "5b" in wan_model.name.lower()
    vae_candidates = (
        ("wan2.2_vae.safetensors", "wan_2.1_vae.safetensors", "wan2.1_vae.safetensors")
        if is_ti2v_5b
        else ("wan_2.1_vae.safetensors", "wan2.1_vae.safetensors", "wan2.2_vae.safetensors")
    )
    vae = _validated_optional_component("SD_CPP_WAN_VAE", root, vae_candidates)
    if vae is not None:
        found["--vae"] = vae
    umt5 = _validated_optional_component(
        "SD_CPP_UMT5XXL",
        root,
        (
            "umt5-xxl-encoder-Q5_K_M.gguf",
            "umt5-xxl-encoder-Q4_K_M.gguf",
            "umt5-xxl-encoder.gguf",
            "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
            "umt5_xxl_fp16.safetensors",
        ),
    )
    if umt5 is None:
        umt5 = _validated_optional_component(
            "SD_CPP_WAN_T5XXL",
            root,
            ("umt5-xxl-encoder-Q5_K_M.gguf", "umt5-xxl-encoder.gguf", "umt5_xxl_fp8_e4m3fn_scaled.safetensors"),
        )
    if umt5 is not None:
        found["--t5xxl"] = umt5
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

    def generate_video(
        self,
        *,
        prompt: str,
        dest_raw_avi: Path,
        width: int,
        height: int,
        video_frames: int,
        steps: int,
        cfg_scale: float,
        flow_shift: float,
        seed: int,
        init_image_path: Path | None = None,
        timeout_sec: int = 420,
    ) -> Path:
        if self._proc is None or self._proc.poll() is not None:
            raise RuntimeError("Ephemeral sd-server is not running.")

        payload: dict[str, Any] = {
            "prompt": sanitize_cli_prompt(prompt),
            "negative_prompt": DEFAULT_WAN_NEGATIVE_PROMPT,
            "width": int(width),
            "height": int(height),
            "video_frames": int(video_frames),
            "fps": 16,
            "seed": max(0, int(seed)),
            "output_format": "avi",
            "preview": "none",
            "sample_params": {
                "sample_method": "euler",
                "sample_steps": int(steps),
                "flow_shift": float(flow_shift),
                "guidance": {"txt_cfg": float(cfg_scale)},
            },
            "vae_tiling_params": {"enabled": True},
        }
        if init_image_path is not None and init_image_path.is_file():
            payload["init_image"] = base64.b64encode(init_image_path.read_bytes()).decode("ascii")

        sub_resp = requests.post(f"{self.base_url}/sdcpp/v1/vid_gen", json=payload, timeout=15)
        try:
            sub_resp.raise_for_status()
            job_id = str(sub_resp.json()["id"])
        finally:
            sub_resp.close()

        deadline = time.monotonic() + max(60, int(timeout_sec))
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError("sd-server terminated unexpectedly while generating video.")
            poll = requests.get(f"{self.base_url}/sdcpp/v1/jobs/{job_id}", timeout=10)
            try:
                poll.raise_for_status()
                data = poll.json()
            finally:
                poll.close()
            status = str(data.get("status", "")).lower()
            if status == "completed":
                b64_vid = ((data.get("result") or {}).get("b64_json") or "").strip()
                if not b64_vid:
                    raise RuntimeError(f"sd-server job {job_id} completed without b64_json video payload.")
                dest_raw_avi.write_bytes(base64.b64decode(b64_vid))
                return dest_raw_avi
            if status in ("failed", "cancelled"):
                err_msg = (data.get("error") or {}).get("message") or status
                raise RuntimeError(f"sd-server job {job_id} {status}: {err_msg}")
            time.sleep(1.0)

        try:
            requests.post(f"{self.base_url}/sdcpp/v1/jobs/{job_id}/cancel", timeout=5).close()
        except requests.RequestException:
            pass
        raise TimeoutError(f"sd-server video job {job_id} timed out after {timeout_sec}s.")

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


def get_active_wan_server() -> BatchSdServerSession | None:
    """Return active batch-scoped sd-server session if running."""
    with _ACTIVE_SERVER_LOCK:
        return _ACTIVE_WAN_SERVER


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
    init_image_path: Path | None = None,
    video_frames: int | None = None,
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
        "--sampling-method", "euler",
        "--seed", str(max(0, int(seed))),
        "-p", safe_prompt,
        "-o", str(safe_out),
    ]

    if preset_key == "wan_video":
        frames = int(video_frames or preset["video_frames"])
        args.extend([
            "--video-frames", str(frames),
            "--flow-shift", str(float(preset.get("flow_shift", 3.0))),
            "-n", DEFAULT_WAN_NEGATIVE_PROMPT,
            "--offload-to-cpu",
            "--vae-tiling",
        ])
        if init_image_path is not None:
            safe_init = Path(
                file_security.resolve_path_within_directory(
                    str(allowed_output_root), str(init_image_path), require_file=True
                )
            )
            args.extend(["-i", str(safe_init)])
        companions = resolve_wan_companions(safe_model, root)
    else:
        args.append("--offload-to-cpu")
        companions = resolve_flux_companions(root)

    for flag, comp_path in companions.items():
        args.extend([flag, str(comp_path)])

    threads = os.getenv("SD_CPP_THREADS", "").strip()
    if threads.isdigit() and 1 <= int(threads) <= 128:
        args.extend(["-t", threads])

    return args


def generate_image_keyframe_with_sd_cpp(
    *,
    prompt: str,
    dest_png: Path,
    allowed_root: Path,
    seed: int = 42000,
    models_root: Path | None = None,
) -> Path:
    """Render a vertical 576x1024 FLUX.1-schnell keyframe PNG via local sd-cli."""
    root = (models_root or get_models_root()).resolve()
    safe_png = Path(
        file_security.resolve_path_within_directory(
            str(allowed_root), str(dest_png), require_file=False
        )
    )
    safe_png.parent.mkdir(parents=True, exist_ok=True)
    flux_model = resolve_preset_model_path("flux_image", models_root=root)
    if flux_model is None:
        raise FileNotFoundError(f"FLUX.1-schnell weight not found in {root}.")

    timeout_sec = max(30, min(600, int(os.getenv("SD_CPP_TIMEOUT_SECONDS", "420"))))
    cli_args = build_sd_cli_args(
        preset_key="flux_image",
        model_path=flux_model,
        prompt=prompt,
        output_path=safe_png,
        allowed_output_root=allowed_root,
        seed=seed,
        models_root=root,
    )
    res = subprocess.run(
        cli_args,
        cwd=str(safe_png.parent),
        shell=False,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    if res.returncode != 0:
        raise RuntimeError(redact_secrets(f"sd-cli FLUX failed ({res.returncode}): {res.stderr.strip()[:400]}"))
    if not safe_png.exists():
        raise RuntimeError(f"sd-cli finished without producing {safe_png.name}")
    return safe_png


def generate_wan_video_with_sd_cpp(
    *,
    prompt: str,
    dest_mp4: Path,
    allowed_root: Path,
    clip_duration: float = 4.0,
    seed: int = 42000,
    init_image_path: Path | None = None,
    models_root: Path | None = None,
) -> Path:
    """
    Generate a true AI-animated 1080x1920@60fps MP4 clip using Wan2.2 / Wan2.1.
    Uses the warm batch `sd-server` when running, otherwise falls back to stateless `sd-cli`.
    """
    root = (models_root or get_models_root()).resolve()
    safe_mp4 = Path(
        file_security.resolve_path_within_directory(
            str(allowed_root), str(dest_mp4), require_file=False
        )
    )
    safe_mp4.parent.mkdir(parents=True, exist_ok=True)

    wan_model = resolve_preset_model_path("wan_video", models_root=root)
    if wan_model is None:
        raise FileNotFoundError(f"Wan2.2/Wan2.1 weight not found in {root}.")

    timeout_sec = max(60, min(1200, int(os.getenv("SD_CPP_TIMEOUT_SECONDS", "420"))))
    preset = MODEL_PRESETS["wan_video"]
    target_frames = int(preset["video_frames"])
    raw_avi = safe_mp4.with_suffix(".avi")

    active_server = get_active_wan_server()
    generated_via_server = False
    if active_server is not None:
        try:
            active_server.generate_video(
                prompt=prompt,
                dest_raw_avi=raw_avi,
                width=int(preset["width"]),
                height=int(preset["height"]),
                video_frames=target_frames,
                steps=int(preset["steps"]),
                cfg_scale=float(preset["cfg_scale"]),
                flow_shift=float(preset.get("flow_shift", 3.0)),
                seed=seed,
                init_image_path=init_image_path,
                timeout_sec=timeout_sec,
            )
            generated_via_server = True
        except Exception as exc:
            logger.warning(redact_secrets(f"sd-server job failed ({exc}); falling back to sd-cli."))

    try:
        if not generated_via_server:
            cli_args = build_sd_cli_args(
                preset_key="wan_video",
                model_path=wan_model,
                prompt=prompt,
                output_path=raw_avi,
                allowed_output_root=allowed_root,
                seed=seed,
                init_image_path=init_image_path,
                video_frames=target_frames,
                models_root=root,
            )
            res = subprocess.run(
                cli_args,
                cwd=str(safe_mp4.parent),
                shell=False,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            if res.returncode != 0:
                raise RuntimeError(redact_secrets(f"sd-cli Wan failed ({res.returncode}): {res.stderr.strip()[:400]}"))
            if not raw_avi.exists():
                raise RuntimeError(f"sd-cli finished without producing {raw_avi.name}")

        slow_factor = max(1.0, min(1.55, float(clip_duration) / 2.05))
        run_ffmpeg_with_nvenc_fallback(
            input_args=["-stream_loop", "-1", "-i", raw_avi.name],
            vf_or_filter=[
                "-t", f"{float(clip_duration):.2f}",
                "-vf", (
                    f"setpts={slow_factor:.3f}*PTS,"
                    "scale=1080:1920:force_original_aspect_ratio=increase:flags=lanczos,"
                    "crop=1080:1920,unsharp=3:3:0.35:3:3:0.2,framerate=fps=60,setsar=1"
                ),
            ],
            output_args=["-an", safe_mp4.name],
            cwd=safe_mp4.parent,
            timeout=120,
        )
        return safe_mp4
    finally:
        if raw_avi.exists():
            raw_avi.unlink(missing_ok=True)


def build_smooth_ken_burns_vf(
    duration_sec: float,
    motion_index: int = 0,
    camera_shake: bool = False,
) -> str:
    """Build supersampled 2160x3840->1080x1920@60fps sinusoidal Ken Burns FFmpeg filter."""
    dur = max(3.0, min(float(duration_sec), 8.0))
    frames = max(60, int(round(dur * 60)))
    ease = f"0.5*(1-cos(PI*on/{frames}))"
    variant = motion_index % 4
    if variant == 0:
        zp = f"zoompan=z='1.0+0.16*({ease})':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s=1080x1920:fps=60"
    elif variant == 1:
        zp = f"zoompan=z='1.18-0.16*({ease})':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s=1080x1920:fps=60"
    elif variant == 2:
        zp = f"zoompan=z='1.14':x='(iw-iw/zoom)*({ease})':y='(ih-ih/zoom)*(0.35+0.3*({ease}))':d={frames}:s=1080x1920:fps=60"
    else:
        zp = f"zoompan=z='1.14':x='(iw-iw/zoom)*(1-({ease}))':y='(ih-ih/zoom)*(0.65-0.3*({ease}))':d={frames}:s=1080x1920:fps=60"
    shake_crop = (
        "scale=1120:1992,crop=1080:1920:x='20+5*sin(t*4.2)':y='36+5*cos(t*3.5)',"
        if camera_shake
        else ""
    )
    return (
        "scale=2160:3840:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop=2160:3840,{zp},{shake_crop}eq=contrast=1.03:saturation=1.06,setsar=1"
    )


def generate_scene_with_sd_cpp(
    *,
    prompt: str,
    dest_mp4: Path,
    allowed_root: Path,
    clip_duration: int = 5,
    seed: int = 42000,
    camera_shake: bool = False,
    motion_index: int = 0,
    models_root: Path | None = None,
    prefer_wan: bool = True,
) -> Path:
    """
    Render one vertical 1080x1920@60fps MP4 clip locally via stable-diffusion.cpp.
    Uses Wan2.2 / Wan2.1 true multi-frame video generation when prefer_wan and SD_CPP_VIDEO_ENABLED=true;
    otherwise generates a FLUX.1-schnell keyframe PNG and animates via supersampled 60fps Ken Burns motion.
    """
    root = (models_root or get_models_root()).resolve()
    safe_mp4 = Path(
        file_security.resolve_path_within_directory(
            str(allowed_root), str(dest_mp4), require_file=False
        )
    )
    safe_mp4.parent.mkdir(parents=True, exist_ok=True)

    video_enabled = os.getenv("SD_CPP_VIDEO_ENABLED", "false").strip().lower() == "true"
    wan_model = (
        resolve_preset_model_path("wan_video", models_root=root)
        if (prefer_wan and video_enabled)
        else None
    )
    if wan_model is not None:
        return generate_wan_video_with_sd_cpp(
            prompt=prompt,
            dest_mp4=safe_mp4,
            allowed_root=allowed_root,
            clip_duration=float(clip_duration),
            seed=seed,
            models_root=root,
        )

    chosen_model = resolve_preset_model_path("flux_image", models_root=root)
    if chosen_model is None:
        raise FileNotFoundError(f"No validated .gguf or .safetensors preset weights found in {root}.")

    timeout_sec = max(30, min(900, int(os.getenv("SD_CPP_TIMEOUT_SECONDS", "420"))))
    raw_output = safe_mp4.with_suffix(".png")
    cli_args = build_sd_cli_args(
        preset_key="flux_image",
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

        vf = build_smooth_ken_burns_vf(clip_duration, motion_index=motion_index, camera_shake=camera_shake)
        run_ffmpeg_with_nvenc_fallback(
            input_args=["-loop", "1", "-i", raw_output.name],
            vf_or_filter=["-vf", vf],
            output_args=["-t", f"{float(clip_duration):.2f}", "-r", "60", "-an", safe_mp4.name],
            cwd=safe_mp4.parent,
            timeout=150,
        )
        return safe_mp4
    finally:
        if raw_output.exists():
            raw_output.unlink(missing_ok=True)


def _select_hero_indices(total: int, budget: int) -> set[int]:
    """Spread Wan2.2 hero slots evenly (hook #1, mid-climax, finale) instead of bunching at start."""
    if budget <= 0 or total <= 0:
        return set()
    if budget >= total:
        return set(range(1, total + 1))
    indices = {1}
    if budget >= 2 and total >= 3:
        indices.add(max(2, (total // 2) + 1))
    for k in range(2, total + 1):
        if len(indices) >= budget:
            break
        indices.add(k)
    return indices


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
    """Generate up to 10 vertical 1080x1920@60fps clips via stable-diffusion.cpp."""
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    target_prompts = prompts[:10]
    wan_budget = max(0, min(10, int(os.getenv("SD_CPP_WAN_CLIPS_PER_SHORT", "2"))))
    hero_slots = _select_hero_indices(len(target_prompts), wan_budget)
    clips: list[str] = []

    for idx, raw_prompt in enumerate(target_prompts, start=1):
        dest_mp4 = out_root / f"sdcpp_{idx:02d}.mp4"
        try:
            rendered = generate_scene_with_sd_cpp(
                prompt=raw_prompt,
                dest_mp4=dest_mp4,
                allowed_root=out_root,
                clip_duration=clip_duration,
                seed=int(base_seed) + idx,
                camera_shake=camera_shake,
                motion_index=idx - 1,
                models_root=models_root,
                prefer_wan=(idx in hero_slots),
            )
            clips.append(str(rendered))
        except Exception as exc:
            logger.warning(redact_secrets(f"sd_cpp_local scene {idx} skipped: {exc}"))
    return clips
