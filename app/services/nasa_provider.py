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

import json
import os
import random
import re
import subprocess
import uuid
from pathlib import Path
from typing import Iterable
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


def fetch_nasa_apod_records(limit: int = 5) -> list[dict[str, str]]:
    """Fetch recent NASA Astronomy Picture of the Day entries from science.nasa.gov."""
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
    return records


def _extract_nasa_asset_urls(nasa_id: str) -> tuple[str | None, str | None]:
    """Query /asset/{nasa_id} and pick best (~medium.mp4 / ~small.mp4) video or image URL."""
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
    return best_video, best_image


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
    """Scale and crop a NASA video or image to 1080x1920@30fps with varied motion."""
    ffmpeg_bin = utils.get_ffmpeg_binary() or "ffmpeg"
    ext = src_path.suffix.lower()
    work_dir = dst_mp4.parent

    if ext in (".jpg", ".jpeg", ".png"):
        frames = max(30, int(round(clip_duration * 30)))
        motion_variant = motion_index % 4
        if motion_variant == 0:
            zp = f"zoompan=z='min(zoom+0.0015,1.20)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s=1080x1920:fps=30"
        elif motion_variant == 1:
            zp = f"zoompan=z='if(lte(zoom,1.0),1.20,max(1.0,zoom-0.0015))':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s=1080x1920:fps=30"
        elif motion_variant == 2:
            zp = f"zoompan=z='1.12':x='min(iw-iw/zoom,on*1.4)':y='ih/2-(ih/zoom/2)':d={frames}:s=1080x1920:fps=30"
        else:
            zp = f"zoompan=z='1.12':x='max(0,(iw-iw/zoom)-on*1.4)':y='ih/2-(ih/zoom/2)':d={frames}:s=1080x1920:fps=30"

        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            src_path.name,
            "-vf",
            (
                "scale=1280:2276:force_original_aspect_ratio=increase,"
                "crop=1280:2276,"
                f"{zp},"
                "setsar=1"
            ),
            "-t",
            f"{clip_duration:.2f}",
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
            f"{clip_duration:.2f}",
            "-vf",
            "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,fps=30,setsar=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-an",
            dst_mp4.name,
        ]

    res = subprocess.run(cmd, cwd=str(work_dir), shell=False, capture_output=True, text=True, timeout=120)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg NASA clip normalization failed: {res.stderr.strip()}")
    return dst_mp4


def download_nasa_videos(
    task_id: str,
    search_terms: list[str],
    output_dir: str,
    audio_duration: float = 45.0,
    max_clip_duration: int = 6,
) -> list[str]:
    """Search NASA Image & Video Library, skip previously used assets, and normalize to 1080x1920@30fps."""
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    needed_clips = max(5, int((audio_duration or 45.0) // max(3, max_clip_duration)) + 1)

    history_file = _used_nasa_history_path()
    persisted_list = _load_used_nasa_ids(history_file)
    previously_used: set[str] = set(persisted_list)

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
                clip_duration=float(max(4, min(max_clip_duration, 6))),
                motion_index=len(clips),
            )
            clips.append(str(norm_dest))
            persisted_list.append(raw_id)
            return True
        except Exception as exc:
            logger.warning(f"Skipping NASA asset {chosen_url}: {exc}")
            return False
        finally:
            if raw_dest.exists():
                raw_dest.unlink(missing_ok=True)

    for query in _expand_queries(search_terms):
        if len(clips) >= needed_clips:
            break
        try:
            resp = safe_nasa_get(
                NASA_SEARCH_ENDPOINT,
                params={"q": query, "media_type": "video,image", "page_size": 25},
            )
            items = list(resp.json().get("collection", {}).get("items", []))
            resp.close()
        except Exception as exc:
            logger.warning(f"NASA search failed for '{query}': {exc}")
            continue

        random.Random(f"{task_id}:{query}").shuffle(items)
        for item in items:
            if len(clips) >= needed_clips:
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
        if len(clips) >= needed_clips:
            break
        _try_download_item(raw_id, item)

    _save_used_nasa_ids(history_file, persisted_list)
    return clips
