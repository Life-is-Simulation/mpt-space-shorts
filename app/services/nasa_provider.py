"""
Verified NASA Public-Domain Media Provider & SSRF Guardrails.

Security guardrails:
- HTTPS-only requests to strictly allowlisted NASA + Cloudflare API hostnames:
  images-api.nasa.gov, images-assets.nasa.gov, science.nasa.gov, apod.nasa.gov,
  api.cloudflare.com.
- Manual redirect validation (allow_redirects=False, max 3 hops).
- 20-second request timeout and 120 MB max download size cap.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
import random
import re
import subprocess
import threading
import uuid
from pathlib import Path
from typing import Iterable, Iterator
from urllib.parse import quote, urljoin, urlparse

import requests
from loguru import logger

from app.utils import file_security, utils
from app.utils.logging_utils import redact_secrets

NASA_ALLOWED_HOSTS: frozenset[str] = frozenset(
    {
        "images-api.nasa.gov",
        "images-assets.nasa.gov",
        "science.nasa.gov",
        "apod.nasa.gov",
        "api.cloudflare.com",
        "api.groq.com",
    }
)
VISUAL_ALLOWED_HOSTS: frozenset[str] = NASA_ALLOWED_HOSTS
NASA_MAX_REDIRECTS = 3
NASA_REQUEST_TIMEOUT = 20
NASA_MAX_DOWNLOAD_BYTES = 120 * 1024 * 1024
NASA_APOD_ENDPOINT = "https://science.nasa.gov/wp-json/wp/v2/apod-basic"
NASA_SEARCH_ENDPOINT = "https://images-api.nasa.gov/search"
NASA_ASSET_ENDPOINT = "https://images-api.nasa.gov/asset/{nasa_id}"

BLOCKED_WEIGHT_EXTS = frozenset({".pkl", ".ckpt", ".pt", ".bin"})


class SSRFError(ValueError):
    """Raised when an outbound URL violates the NASA HTTPS allowlist or redirect policy."""


def validate_nasa_url(url: str) -> str:
    """Validate that url is HTTPS, has no embedded credentials, and targets an allowlisted NASA host."""
    if not isinstance(url, str) or not url.strip():
        raise SSRFError("Empty URL is not allowed.")
    parsed = urlparse(url.strip())
    if parsed.scheme.lower() != "https":
        raise SSRFError(f"Blocked non-HTTPS URL: {url}")
    if parsed.username is not None or parsed.password is not None:
        raise SSRFError(f"Blocked URL with userinfo: {url}")
    if parsed.port not in (None, 443):
        raise SSRFError(f"Blocked non-443 port in URL: {url}")

    hostname = (parsed.hostname or "").lower().rstrip(".")
    if hostname not in NASA_ALLOWED_HOSTS:
        raise SSRFError(f"Blocked non-allowlisted host '{hostname}' in URL: {url}")
    return url.strip()


def safe_visual_request(
    method: str,
    url: str,
    *,
    params: dict[str, str | int] | None = None,
    json_payload: dict | None = None,
    headers: dict[str, str] | None = None,
    stream: bool = False,
    timeout: int | tuple[int, int] = NASA_REQUEST_TIMEOUT,
) -> requests.Response:
    """Perform an HTTPS request strictly on allowlisted hosts with manual redirect checks."""
    current_url = validate_nasa_url(url)
    current_params = params
    req_headers = {"User-Agent": "mpt-space-shorts/1.3.11"}
    if headers:
        req_headers.update(headers)

    for _hop in range(NASA_MAX_REDIRECTS + 1):
        try:
            upper_method = method.upper()
            if upper_method == "GET":
                resp = requests.get(
                    current_url,
                    params=current_params,
                    headers=req_headers,
                    timeout=timeout,
                    allow_redirects=False,
                    stream=stream,
                )
            elif upper_method == "POST":
                resp = requests.post(
                    current_url,
                    params=current_params,
                    json=json_payload,
                    headers=req_headers,
                    timeout=timeout,
                    allow_redirects=False,
                    stream=stream,
                )
            else:
                resp = requests.request(
                    method=upper_method,
                    url=current_url,
                    params=current_params,
                    json=json_payload,
                    headers=req_headers,
                    timeout=timeout,
                    allow_redirects=False,
                    stream=stream,
                )
        except Exception as exc:
            raise RuntimeError(redact_secrets(f"Visual request failed: {exc}")) from exc

        if resp.status_code in (301, 302, 303, 307, 308):
            location = resp.headers.get("Location")
            resp.close()
            if not location:
                raise SSRFError(f"Redirect without Location header from {current_url}")
            next_url = urljoin(current_url, location)
            current_url = validate_nasa_url(next_url)
            current_params = None
            continue

        if resp.status_code >= 400:
            detail = redact_secrets(resp.text[:300])
            code = resp.status_code
            resp.close()
            raise requests.HTTPError(
                f"HTTP {code} from {urlparse(current_url).hostname}: {detail}"
            )
        return resp

    raise SSRFError(f"Exceeded max redirect hops ({NASA_MAX_REDIRECTS}) for {url}")


def safe_nasa_get(
    url: str,
    *,
    params: dict[str, str | int] | None = None,
    stream: bool = False,
) -> requests.Response:
    """Perform an HTTPS GET strictly on allowlisted hosts with manual redirect checks."""
    return safe_visual_request("GET", url, params=params, stream=stream)


def safe_download_nasa_file(url: str, dest_path: Path, allowed_root: Path) -> Path:
    """Download a verified NASA media asset strictly inside allowed_root under the 120 MB cap."""
    safe_dest = Path(
        file_security.resolve_path_within_directory(
            str(allowed_root), str(dest_path), require_file=False
        )
    )
    safe_dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = Path(
        file_security.resolve_path_within_directory(
            str(allowed_root),
            str(safe_dest.parent / f".{safe_dest.name}.{uuid.uuid4().hex[:8]}.part"),
            require_file=False,
        )
    )

    resp = safe_nasa_get(url, stream=True)
    total = 0
    try:
        content_length = resp.headers.get("Content-Length")
        if content_length and content_length.isdigit() and int(content_length) > NASA_MAX_DOWNLOAD_BYTES:
            raise ValueError(f"Asset exceeds 120 MB cap ({content_length} bytes)")

        with tmp_path.open("wb") as handle:
            for chunk in resp.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                total += len(chunk)
                if total > NASA_MAX_DOWNLOAD_BYTES:
                    raise ValueError(f"Asset stream exceeded 120 MB cap: {url}")
                handle.write(chunk)
        tmp_path.replace(safe_dest)
        return safe_dest
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    finally:
        resp.close()


_BATCH_CACHE_LOCK = threading.Lock()
_BATCH_SESSION_ACTIVE = False
_BATCH_APOD_CACHE: list[dict[str, str]] | None = None
_BATCH_SEARCH_CACHE: dict[str, list[dict]] = {}
_BATCH_ASSET_CACHE: dict[str, tuple[str | None, str | None]] = {}
_BATCH_SESSION_USED_IDS: set[str] = set()

_NASA_JUNK_WORDS = frozenset(
    {
        "chart", "graph", "plot", "diagram", "infographic", "press conference",
        "portrait", "headshot", "selfie", "interview", "ceremony", "logo",
        "poster", "banner", "table", "spectrum", "histogram",
    }
)


@contextmanager
def nasa_batch_session() -> Iterator[None]:
    """Share APOD, NASA query search results, and used IDs across a batch/catch-up run (re-entrant)."""
    global _BATCH_SESSION_ACTIVE, _BATCH_APOD_CACHE
    with _BATCH_CACHE_LOCK:
        is_outer = not _BATCH_SESSION_ACTIVE
        if is_outer:
            _BATCH_SESSION_ACTIVE = True
            _BATCH_APOD_CACHE = None
            _BATCH_SEARCH_CACHE.clear()
            _BATCH_ASSET_CACHE.clear()
            _BATCH_SESSION_USED_IDS.clear()
    try:
        yield
    finally:
        if is_outer:
            with _BATCH_CACHE_LOCK:
                _BATCH_SESSION_ACTIVE = False
                _BATCH_APOD_CACHE = None
                _BATCH_SEARCH_CACHE.clear()
                _BATCH_ASSET_CACHE.clear()
                _BATCH_SESSION_USED_IDS.clear()


def _is_relevant_nasa_item(item: dict) -> bool:
    data_list = item.get("data") or [{}]
    meta = data_list[0] if isinstance(data_list[0], dict) else {}
    text = f"{meta.get('title', '')} {meta.get('description', '')}".lower()
    return not any(bad in text for bad in _NASA_JUNK_WORDS)


def _score_nasa_item(item: dict, query_tokens: set[str]) -> float:
    data_list = item.get("data") or [{}]
    meta = data_list[0] if isinstance(data_list[0], dict) else {}
    text = f"{meta.get('title', '')} {meta.get('description', '')}".lower()
    media_type = str(meta.get("media_type", "")).lower()
    words = set(re.findall(r"[a-z0-9]{3,}", text))
    overlap = len(words & query_tokens)
    video_bonus = 2.5 if media_type == "video" else 0.0
    return video_bonus + overlap


def fetch_nasa_apod_records(limit: int = 5) -> list[dict[str, str]]:
    """Fetch recent NASA Astronomy Picture of the Day entries from science.nasa.gov (session-cached)."""
    global _BATCH_APOD_CACHE
    with _BATCH_CACHE_LOCK:
        if _BATCH_SESSION_ACTIVE and _BATCH_APOD_CACHE is not None:
            return list(_BATCH_APOD_CACHE[:limit])

    try:
        resp = safe_nasa_get(NASA_APOD_ENDPOINT, params={"page": 1, "per_page": limit})
        payload = resp.json()
        resp.close()
    except Exception as exc:
        logger.warning(f"NASA APOD fetch unavailable: {exc}")
        return []

    records: list[dict[str, str]] = []
    if isinstance(payload, list):
        for entry in payload[:limit]:
            if isinstance(entry, dict):
                records.append(
                    {
                        "date": str(entry.get("date", "")),
                        "title": str(entry.get("title", "")),
                        "explanation": str(entry.get("explanation", ""))[:400],
                        "url": str(entry.get("url", "")),
                    }
                )
    with _BATCH_CACHE_LOCK:
        if _BATCH_SESSION_ACTIVE:
            _BATCH_APOD_CACHE = list(records)
    return records


def _extract_nasa_asset_urls(nasa_id: str) -> tuple[str | None, str | None]:
    """Query /asset/{nasa_id} and pick best (~medium.mp4 / ~small.mp4) video or image URL."""
    with _BATCH_CACHE_LOCK:
        if _BATCH_SESSION_ACTIVE and nasa_id in _BATCH_ASSET_CACHE:
            return _BATCH_ASSET_CACHE[nasa_id]

    asset_url = NASA_ASSET_ENDPOINT.format(nasa_id=quote(nasa_id, safe=""))
    try:
        resp = safe_nasa_get(asset_url)
        payload = resp.json()
        resp.close()
    except Exception:
        return None, None

    items = payload.get("collection", {}).get("items", []) if isinstance(payload, dict) else []
    videos: list[str] = []
    images: list[str] = []
    for item in items:
        href = item.get("href") if isinstance(item, dict) else None
        if not isinstance(href, str):
            continue
        try:
            valid = validate_nasa_url(href)
        except SSRFError:
            continue
        lower = valid.lower()
        if lower.endswith(".mp4"):
            videos.append(valid)
        elif lower.endswith((".jpg", ".jpeg", ".png")):
            images.append(valid)

    best_video = next(
        (u for u in videos if "~medium.mp4" in u or "~small.mp4" in u),
        videos[0] if videos else None,
    )
    best_image = next(
        (u for u in images if "~large.jpg" in u or "~medium.jpg" in u or "~orig." in u),
        images[0] if images else None,
    )
    result = (best_video, best_image)
    with _BATCH_CACHE_LOCK:
        if _BATCH_SESSION_ACTIVE:
            _BATCH_ASSET_CACHE[nasa_id] = result
    return result


def _sanitize_token(name: str, fallback: str = "nasa_asset") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name).lstrip(".")[:72]
    return cleaned if cleaned and cleaned not in (".", "..") else fallback


def _expand_queries(search_terms: Iterable[str]) -> list[str]:
    stop_words = {"nasa", "esa", "video", "animation", "simulation", "study", "data"}
    expanded: list[str] = []
    seen: set[str] = set()

    def _add(q: str) -> None:
        cleaned = re.sub(r"\s+", " ", q).strip()
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            expanded.append(cleaned)

    for raw in search_terms:
        ascii_q = re.sub(r"[^A-Za-z0-9\s]", " ", str(raw))
        _add(ascii_q)
        toks = [t for t in ascii_q.split() if t.lower() not in stop_words and len(t) >= 3]
        if len(toks) >= 2:
            _add(" ".join(toks[:2]))
        for t in toks:
            if len(t) >= 4:
                _add(t)

    for fb in ("hubble nebula", "galaxy", "deep space"):
        _add(fb)
    return expanded


def _used_nasa_history_path() -> Path | None:
    """Resolve optional persistent used-asset registry inside state/ safely."""
    raw = os.getenv("NASA_STATE_DIR", "/MoneyPrinterTurbo/state").strip()
    if not raw:
        return None
    root = Path(raw).resolve()
    if not root.exists():
        return None
    return Path(
        file_security.resolve_path_within_directory(
            str(root), str(root / "used_nasa_ids.json"), require_file=False
        )
    )


def _load_used_nasa_ids(history_file: Path | None) -> list[str]:
    if history_file is None or not history_file.exists():
        return []
    try:
        data = json.loads(history_file.read_text(encoding="utf-8"))
        return [str(x) for x in data if isinstance(x, str)] if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def _save_used_nasa_ids(history_file: Path | None, used_ids: list[str]) -> None:
    if history_file is None:
        return
    try:
        history_file.write_text(json.dumps(used_ids[-600:], indent=2), encoding="utf-8")
    except OSError as exc:
        logger.warning(f"Could not persist NASA asset history: {exc}")


def _normalize_clip_vertical_1080x1920(
    src_path: Path,
    dst_mp4: Path,
    clip_duration: float = 5.0,
    motion_index: int = 0,
) -> Path:
    """Scale and animate a NASA video or image to smooth supersampled 1080x1920@60fps."""
    ffmpeg_bin = utils.get_ffmpeg_binary() or "ffmpeg"
    ext = src_path.suffix.lower()
    work_dir = dst_mp4.parent

    if ext in (".jpg", ".jpeg", ".png"):
        dur = max(3.0, min(float(clip_duration), 8.0))
        frames = max(60, int(round(dur * 60)))
        motion_variant = motion_index % 4
        # Supersample at 2160x3840 + sinusoidal ease-in-out (smooth, zero jitter)
        ease = f"0.5*(1-cos(PI*on/{frames}))"
        if motion_variant == 0:
            zp = f"zoompan=z='1.0+0.16*({ease})':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s=1080x1920:fps=60"
        elif motion_variant == 1:
            zp = f"zoompan=z='1.18-0.16*({ease})':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s=1080x1920:fps=60"
        elif motion_variant == 2:
            zp = f"zoompan=z='1.14':x='(iw-iw/zoom)*({ease})':y='(ih-ih/zoom)*(0.35+0.3*({ease}))':d={frames}:s=1080x1920:fps=60"
        else:
            zp = f"zoompan=z='1.14':x='(iw-iw/zoom)*(1-({ease}))':y='(ih-ih/zoom)*(0.65-0.3*({ease}))':d={frames}:s=1080x1920:fps=60"

        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-loop",
            "1",
            "-i",
            src_path.name,
            "-vf",
            (
                "scale=2160:3840:force_original_aspect_ratio=increase:flags=lanczos,"
                "crop=2160:3840,"
                f"{zp},"
                "eq=contrast=1.03:saturation=1.05,setsar=1"
            ),
            "-t",
            f"{dur:.2f}",
            "-r",
            "60",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-an",
            dst_mp4.name,
        ]
    else:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-stream_loop",
            "-1",
            "-i",
            src_path.name,
            "-t",
            f"{float(clip_duration):.2f}",
            "-vf",
            "scale=1080:1920:force_original_aspect_ratio=increase:flags=lanczos,crop=1080:1920,fps=60,setsar=1",
            "-r",
            "60",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-an",
            dst_mp4.name,
        ]

    res = subprocess.run(cmd, cwd=str(work_dir), shell=False, capture_output=True, text=True, timeout=180)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg NASA clip normalization failed: {res.stderr.strip()}")
    return dst_mp4


def _search_nasa_library_cached(query: str) -> list[dict]:
    q_key = re.sub(r"\s+", " ", query).strip().lower()
    with _BATCH_CACHE_LOCK:
        if _BATCH_SESSION_ACTIVE and q_key in _BATCH_SEARCH_CACHE:
            return list(_BATCH_SEARCH_CACHE[q_key])

    resp = safe_nasa_get(
        NASA_SEARCH_ENDPOINT,
        params={"q": query, "media_type": "video,image", "page_size": 50},
    )
    try:
        items = list(resp.json().get("collection", {}).get("items", []))
    finally:
        resp.close()

    with _BATCH_CACHE_LOCK:
        if _BATCH_SESSION_ACTIVE:
            _BATCH_SEARCH_CACHE[q_key] = list(items)
    return items


def download_nasa_videos(
    task_id: str,
    search_terms: list[str],
    output_dir: str,
    audio_duration: float = 45.0,
    max_clip_duration: int = 6,
    *,
    needed_clips: int | None = None,
    topic: str = "",
) -> list[str]:
    """Search NASA Image & Video Library with topic-relevance scoring and normalize to 1080x1920@60fps."""
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    clip_sec = float(max(4, min(max_clip_duration, 6)))
    target_clips = (
        max(1, int(needed_clips))
        if needed_clips is not None
        else max(5, int((audio_duration or 45.0) // clip_sec) + 1)
    )

    history_file = _used_nasa_history_path()
    persisted_list = _load_used_nasa_ids(history_file)
    previously_used: set[str] = set(persisted_list)
    with _BATCH_CACHE_LOCK:
        if _BATCH_SESSION_ACTIVE:
            previously_used |= _BATCH_SESSION_USED_IDS

    query_tokens = set(re.findall(r"[a-z0-9]{3,}", f"{topic} {' '.join(search_terms)}".lower()))
    clips: list[str] = []
    seen_ids: set[str] = set()
    deferred_reusable: list[tuple[str, dict]] = []

    def _try_download_item(raw_id: str, item: dict) -> bool:
        safe_id = _sanitize_token(raw_id)
        video_url, image_url = _extract_nasa_asset_urls(raw_id)
        if not image_url:
            for link in item.get("links") or []:
                href = link.get("href") if isinstance(link, dict) else None
                if isinstance(href, str):
                    try:
                        image_url = validate_nasa_url(href)
                        break
                    except SSRFError:
                        continue

        chosen_url = video_url or image_url
        if not chosen_url:
            return False

        ext = Path(urlparse(chosen_url).path).suffix.lower()
        if ext not in (".mp4", ".jpg", ".jpeg", ".png"):
            ext = ".mp4" if video_url else ".jpg"

        raw_dest = out_root / f"raw_{len(clips) + 1:02d}_{safe_id}{ext}"
        norm_dest = out_root / f"nasa_{len(clips) + 1:02d}_{safe_id}.mp4"
        try:
            downloaded = safe_download_nasa_file(chosen_url, raw_dest, out_root)
            _normalize_clip_vertical_1080x1920(
                downloaded,
                norm_dest,
                clip_duration=clip_sec,
                motion_index=len(clips),
            )
            clips.append(str(norm_dest))
            persisted_list.append(raw_id)
            with _BATCH_CACHE_LOCK:
                if _BATCH_SESSION_ACTIVE:
                    _BATCH_SESSION_USED_IDS.add(raw_id)
            return True
        except Exception as exc:
            logger.warning(f"Skipping NASA asset {chosen_url}: {exc}")
            return False
        finally:
            if raw_dest.exists():
                raw_dest.unlink(missing_ok=True)

    for query in _expand_queries(search_terms):
        if len(clips) >= target_clips:
            break
        try:
            items = _search_nasa_library_cached(query)
        except Exception as exc:
            logger.warning(f"NASA search failed for '{query}': {exc}")
            continue

        # Filter out non-visual diagrams/portraits and sort by topic relevance + video priority
        filtered = [it for it in items if _is_relevant_nasa_item(it)] or items
        rng = random.Random(f"{task_id}:{query}")
        rng.shuffle(filtered)
        filtered.sort(key=lambda it: _score_nasa_item(it, query_tokens), reverse=True)

        for item in filtered:
            if len(clips) >= target_clips:
                break
            data_list = item.get("data") or [{}]
            raw_id = str(data_list[0].get("nasa_id", "")).strip()
            if not raw_id or raw_id in seen_ids:
                continue
            seen_ids.add(raw_id)
            if raw_id in previously_used:
                deferred_reusable.append((raw_id, item))
                continue
            _try_download_item(raw_id, item)

    for raw_id, item in deferred_reusable:
        if len(clips) >= target_clips:
            break
        _try_download_item(raw_id, item)

    _save_used_nasa_ids(history_file, persisted_list)
    return clips
