"""Post-generation and post-upload video quality, freeze, duplication, and AI-slop analyzer."""

from __future__ import annotations

import datetime as dt
import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger
from PIL import Image

from app.utils import file_security, utils

TARGET_SHORT_DURATION_SEC = 80.0
MIN_TARGET_DURATION_SEC = 65.0

_AI_SLOP_PHRASES_RE = re.compile(
    r"\b("
    r"in this short|in today's video|you'll watch|this animation bridges|"
    r"buckle up|mind[- ]blowing|did you know that|let's dive in|"
    r"welcome back|don't forget to subscribe|smash that like|"
    r"stays tuned|stay tuned for more|let us explore|embark on a journey"
    r")\b",
    re.IGNORECASE,
)

_STOP_WORDS = frozenset(
    {
        "about", "above", "after", "again", "against", "almost", "along", "also",
        "among", "another", "around", "because", "before", "behind", "below",
        "between", "beyond", "could", "during", "earth", "every", "first",
        "from", "further", "imagine", "into", "just", "like", "might", "more",
        "most", "near", "never", "other", "over", "same", "should", "since",
        "some", "space", "still", "such", "suppose", "than", "that", "their",
        "them", "then", "there", "these", "they", "this", "those", "through",
        "under", "until", "very", "watch", "what", "when", "where", "which",
        "while", "with", "within", "without", "would", "your",
    }
)


@dataclass
class VideoAnalysisResult:
    video_key: str
    title: str
    topic: str
    output_mp4: str
    uploaded_video_id: str = ""
    duration_sec: float = 0.0
    voiceover_duration_sec: float = 0.0
    fps: float = 0.0
    width: int = 0
    height: int = 0
    word_count: int = 0
    clip_count: int = 0
    ai_scene_count: int = 0
    nasa_clip_count: int = 0
    frozen_sec: float = 0.0
    freeze_segments: int = 0
    intra_duplicate_ratio: float = 0.0
    cross_video_matches: list[str] = field(default_factory=list)
    slop_phrases: list[str] = field(default_factory=list)
    topic_relevance_score: float = 1.0
    quality_score: int = 100
    worth_publishing: bool = True
    verdict: str = "KEEP"
    issues: list[str] = field(default_factory=list)
    analyzed_at_utc: str = ""
    frame_hashes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_dhash(image_path: Path) -> str:
    """Compute a 64-bit hexadecimal difference hash (dHash) for near-duplicate detection."""
    with Image.open(image_path) as img:
        gray = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
        pixels = list(gray.getdata())
    bits = 0
    for row in range(8):
        offset = row * 9
        for col in range(8):
            bits = (bits << 1) | (1 if pixels[offset + col] > pixels[offset + col + 1] else 0)
    return f"{bits:016x}"


def hamming_distance(hex_a: str, hex_b: str) -> int:
    """Return bit-level Hamming distance between two 64-bit hex hashes."""
    return (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()


def _extract_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z]{4,}", (text or "").lower())
    return {w for w in words if w not in _STOP_WORDS}


def compute_topic_relevance(
    *,
    topic: str,
    narration_script: str,
    scene_prompts: list[str],
    search_queries: list[str],
) -> float:
    """Measure overlap between core script/topic astronomy keywords and visual prompts/queries."""
    script_tokens = _extract_tokens(f"{topic} {narration_script}")
    visual_tokens = _extract_tokens(" ".join([*scene_prompts, *search_queries]))
    if not script_tokens:
        return 1.0
    if not visual_tokens:
        return 0.0
    overlap = len(script_tokens & visual_tokens)
    # 5+ shared domain terms across script & visual prompts = strong alignment
    return round(min(1.0, overlap / max(4, min(8, len(script_tokens) // 3))), 3)


def probe_video_stream(mp4_path: Path) -> dict[str, Any]:
    """Read container duration, resolution, fps, and codec metadata via ffprobe."""
    ffmpeg_bin = utils.get_ffmpeg_binary() or "ffmpeg"
    ffprobe_bin = str(Path(ffmpeg_bin).with_name("ffprobe"))
    if not Path(ffprobe_bin).exists():
        ffprobe_bin = "ffprobe"
    try:
        res = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,width,height,r_frame_rate,duration",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                mp4_path.name,
            ],
            cwd=str(mp4_path.parent),
            shell=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
        if res.returncode != 0:
            return {}
        payload = json.loads(res.stdout or "{}")
        streams = payload.get("streams") or [{}]
        stream = streams[0] if streams else {}
        fmt = payload.get("format") or {}
        raw_rate = str(stream.get("r_frame_rate", "0/1") or "0/1")
        fps = 0.0
        if "/" in raw_rate:
            num, den = raw_rate.split("/", 1)
            fps = float(num) / max(1.0, float(den))
        else:
            fps = float(raw_rate)
        dur = float(stream.get("duration") or fmt.get("duration") or 0.0)
        return {
            "duration_sec": round(dur, 2),
            "width": int(stream.get("width") or 0),
            "height": int(stream.get("height") or 0),
            "fps": round(fps, 2),
            "codec": str(stream.get("codec_name") or ""),
        }
    except Exception:
        return {}


def detect_frozen_segments(mp4_path: Path) -> tuple[float, int]:
    """Run FFmpeg freezedetect (-50dB, >=1.5s static window) to measure frozen frame seconds."""
    ffmpeg_bin = utils.get_ffmpeg_binary() or "ffmpeg"
    try:
        res = subprocess.run(
            [
                ffmpeg_bin,
                "-hide_banner",
                "-i",
                mp4_path.name,
                "-vf",
                "freezedetect=n=0.003:d=1.5",
                "-an",
                "-f",
                "null",
                "-",
            ],
            cwd=str(mp4_path.parent),
            shell=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        stderr = res.stderr or ""
        durations = [
            float(m.group(1))
            for m in re.finditer(r"freeze_duration:\s*([0-9]+(?:\.[0-9]+)?)", stderr)
        ]
        return round(sum(durations), 2), len(durations)
    except Exception:
        return 0.0, 0


def sample_frame_hashes(mp4_path: Path, duration_sec: float, max_samples: int = 16) -> list[str]:
    """Extract evenly spaced PNG frames into a temp directory and compute 64-bit dHashes."""
    ffmpeg_bin = utils.get_ffmpeg_binary() or "ffmpeg"
    dur = max(2.0, float(duration_sec or 10.0))
    fps_sample = max(0.15, min(1.0, max_samples / dur))
    tmp_dir = Path(tempfile.mkdtemp(prefix="mpt_analyze_"))
    try:
        res = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(mp4_path),
                "-vf",
                f"fps={fps_sample:.4f},scale=180:320",
                str(tmp_dir / "frame_%03d.png"),
            ],
            shell=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if res.returncode != 0:
            return []
        hashes: list[str] = []
        for frame_file in sorted(tmp_dir.glob("frame_*.png"))[:max_samples]:
            try:
                hashes.append(compute_dhash(frame_file))
            except Exception:
                continue
        return hashes
    except Exception:
        return []
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _intra_duplicate_ratio(hashes: list[str]) -> float:
    if len(hashes) < 2:
        return 0.0
    dups = 0
    for idx in range(1, len(hashes)):
        # Near-identical consecutive frame (frozen segment) OR repeated shot anywhere earlier
        if any(hamming_distance(hashes[idx], prev) <= 4 for prev in hashes[:idx]):
            dups += 1
    return round(dups / max(1, len(hashes) - 1), 3)


def _hash_registry_path(state_dir: Path) -> Path:
    return Path(
        file_security.resolve_path_within_directory(
            str(state_dir.resolve()),
            str(state_dir.resolve() / "analyzed_frame_hashes.json"),
            require_file=False,
        )
    )


def load_hash_registry(state_dir: Path) -> dict[str, list[str]]:
    path = _hash_registry_path(state_dir)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_hash_registry(state_dir: Path, registry: dict[str, list[str]]) -> None:
    path = _hash_registry_path(state_dir)
    # Keep bounded history of the 200 most recent videos
    trimmed_keys = list(registry.keys())[-200:]
    trimmed = {k: registry[k] for k in trimmed_keys}
    path.write_text(json.dumps(trimmed, indent=2), encoding="utf-8")


def analyze_short_item(
    item: dict[str, Any],
    *,
    state_dir: Path,
    prior_hashes: dict[str, list[str]] | None = None,
    min_duration_sec: float = MIN_TARGET_DURATION_SEC,
) -> VideoAnalysisResult:
    """Audit a single Short for duration, frozen frames, duplication, relevance, and AI slop."""
    mp4_raw = str(item.get("output_mp4", "") or "").strip()
    mp4_path = Path(mp4_raw) if mp4_raw else Path("")
    video_key = f"{item.get('topic', '')[:48]}::{mp4_path.name}"
    topic = str(item.get("topic", "") or "")
    title = str(item.get("title", "") or mp4_path.stem)
    script = str(item.get("narration_script", "") or "")
    prompts = [str(p) for p in (item.get("scene_image_prompts") or []) if isinstance(p, str)]
    queries = [str(q) for q in (item.get("nasa_search_queries") or []) if isinstance(q, str)]

    word_count = len(script.split())
    slop_hits = sorted({m.group(0).lower() for m in _AI_SLOP_PHRASES_RE.finditer(script)})
    relevance = compute_topic_relevance(
        topic=topic,
        narration_script=script,
        scene_prompts=prompts,
        search_queries=queries,
    )

    issues: list[str] = []
    score = 100

    meta = probe_video_stream(mp4_path) if mp4_raw and mp4_path.is_file() else {}
    dur = float(meta.get("duration_sec", 0.0) or 0.0)
    fps = float(meta.get("fps", 0.0) or 0.0)
    width = int(meta.get("width", 0) or 0)
    height = int(meta.get("height", 0) or 0)

    voice_dur = 0.0
    if mp4_raw and mp4_path.parent.exists():
        wav = mp4_path.parent / "voiceover.wav"
        if wav.is_file():
            voice_dur = float(probe_video_stream(wav).get("duration_sec", 0.0) or 0.0)
        clip_files = [
            p
            for p in mp4_path.parent.iterdir()
            if p.is_file() and p.suffix.lower() == ".mp4" and p.name != mp4_path.name
        ]
        clip_count = len(clip_files)
    else:
        clip_count = 0

    if not mp4_raw or not mp4_path.is_file() or mp4_path.stat().st_size < 10_000:
        issues.append("Rendered MP4 missing or corrupted")
        return VideoAnalysisResult(
            video_key=video_key,
            title=title,
            topic=topic,
            output_mp4=mp4_raw,
            uploaded_video_id=str(item.get("uploaded_video_id", "") or ""),
            word_count=word_count,
            slop_phrases=slop_hits,
            topic_relevance_score=relevance,
            quality_score=0,
            worth_publishing=False,
            verdict="REGENERATE",
            issues=issues,
            analyzed_at_utc=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )

    frozen_sec, freeze_segs = detect_frozen_segments(mp4_path)
    hashes = sample_frame_hashes(mp4_path, dur)
    intra_dup = _intra_duplicate_ratio(hashes)

    registry = prior_hashes if prior_hashes is not None else load_hash_registry(state_dir)
    cross_matches: list[str] = []
    if hashes:
        for other_key, other_hashes in registry.items():
            if other_key == str(mp4_path):
                continue
            shared = sum(
                1 for h in hashes if any(hamming_distance(h, oh) <= 4 for oh in other_hashes)
            )
            if shared >= 2:
                cross_matches.append(f"{Path(other_key).parent.name} ({shared} matching frames)")

    # Scoring & slop diagnostics
    if dur < min_duration_sec:
        shortfall = round(min_duration_sec - dur, 1)
        issues.append(f"Too short ({dur:.1f}s < {min_duration_sec:.0f}s target, -{shortfall}s)")
        score -= 22 if dur < 50.0 else 10

    if frozen_sec >= 2.0:
        issues.append(f"Frozen frame tail/hold detected ({frozen_sec:.1f}s across {freeze_segs} segment(s))")
        score -= min(40, int(round(frozen_sec * 2.5)))

    if intra_dup > 0.20:
        issues.append(f"High intra-video frame repetition ({int(intra_dup * 100)}%)")
        score -= min(25, int(round(intra_dup * 45)))

    if cross_matches:
        issues.append(f"Reused frames found in other videos: {', '.join(cross_matches[:3])}")
        score -= min(30, 15 * len(cross_matches))

    if slop_hits:
        issues.append(f"AI-slop phrasing: {', '.join(slop_hits)}")
        score -= min(20, 8 * len(slop_hits))

    if relevance < 0.35:
        issues.append(f"Low script-to-visual keyword alignment ({int(relevance * 100)}%)")
        score -= 18

    if fps and fps < 50.0:
        issues.append(f"Lower frame rate ({fps:.0f}fps < 60fps smooth target)")
        score -= 8

    if width != 1080 or height != 1920:
        issues.append(f"Unexpected resolution {width}x{height} (expected 1080x1920)")
        score -= 15

    score = max(0, min(100, int(score)))
    if score >= 75 and frozen_sec < 3.0 and not cross_matches:
        verdict = "KEEP"
        worth = True
    elif score >= 50:
        verdict = "REVIEW"
        worth = True
    else:
        verdict = "REGENERATE"
        worth = False

    if hashes:
        registry[str(mp4_path)] = hashes
        if prior_hashes is None:
            save_hash_registry(state_dir, registry)

    return VideoAnalysisResult(
        video_key=video_key,
        title=title,
        topic=topic,
        output_mp4=str(mp4_path),
        uploaded_video_id=str(item.get("uploaded_video_id", "") or ""),
        duration_sec=dur,
        voiceover_duration_sec=voice_dur,
        fps=fps,
        width=width,
        height=height,
        word_count=word_count,
        clip_count=clip_count,
        ai_scene_count=int(item.get("ai_scene_count", 0) or 0),
        nasa_clip_count=int(item.get("nasa_clip_count", 0) or 0),
        frozen_sec=frozen_sec,
        freeze_segments=freeze_segs,
        intra_duplicate_ratio=intra_dup,
        cross_video_matches=cross_matches,
        slop_phrases=slop_hits,
        topic_relevance_score=relevance,
        quality_score=score,
        worth_publishing=worth,
        verdict=verdict,
        issues=issues,
        analyzed_at_utc=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        frame_hashes=hashes,
    )


def analyze_batch_directory(
    batch_dir: Path,
    *,
    state_dir: Path,
    min_duration_sec: float = MIN_TARGET_DURATION_SEC,
) -> list[VideoAnalysisResult]:
    """Analyze every Short in batch_plan.json (plus orphan subfolders) and write analysis_report.json."""
    plan_path = batch_dir / "batch_plan.json"
    items: list[dict[str, Any]] = []
    if plan_path.exists():
        try:
            data = json.loads(plan_path.read_text(encoding="utf-8"))
            items = list(data.get("shorts") or [])
        except (OSError, json.JSONDecodeError):
            items = []

    known_dirs = {Path(str(it.get("output_mp4", ""))).parent.name for it in items if it.get("output_mp4")}
    for sub in sorted(batch_dir.iterdir()):
        if not sub.is_dir() or sub.name.startswith("_") or sub.name in known_dirs:
            continue
        mp4 = next(sub.glob("*_final.mp4"), None) or next(sub.glob("*.mp4"), None)
        if mp4 is not None:
            items.append(
                {
                    "topic": sub.name,
                    "title": sub.name,
                    "narration_script": "",
                    "scene_image_prompts": [],
                    "nasa_search_queries": [],
                    "output_mp4": str(mp4),
                }
            )

    registry = load_hash_registry(state_dir)
    results: list[VideoAnalysisResult] = []
    for it in items:
        res = analyze_short_item(
            it,
            state_dir=state_dir,
            prior_hashes=registry,
            min_duration_sec=min_duration_sec,
        )
        results.append(res)
        it["analysis_score"] = res.quality_score
        it["analysis_verdict"] = res.verdict
        it["analysis_issues"] = res.issues

    save_hash_registry(state_dir, registry)
    report_path = batch_dir / "analysis_report.json"
    report_path.write_text(
        json.dumps(
            {
                "batch_dir": str(batch_dir),
                "analyzed_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "results": [r.to_dict() for r in results],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if plan_path.exists() and items:
        try:
            plan_data = json.loads(plan_path.read_text(encoding="utf-8"))
            if isinstance(plan_data, dict) and isinstance(plan_data.get("shorts"), list):
                plan_path.write_text(json.dumps(plan_data, indent=2), encoding="utf-8")
        except (OSError, json.JSONDecodeError):
            pass

    for r in results:
        logger.info(
            f"[Analyzer] {Path(r.output_mp4).parent.name}: score={r.quality_score}/100 "
            f"verdict={r.verdict} dur={r.duration_sec}s freeze={r.frozen_sec}s issues={len(r.issues)}"
        )
    return results
