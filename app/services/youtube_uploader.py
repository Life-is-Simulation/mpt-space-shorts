"""
Staggered YouTube Shorts Uploader (YouTube Data API v3).

Security & Docker OAuth configuration:
- Stores client_secrets.json and token.json strictly inside ./state/.
- Uses port 8081 (open_browser=False) so it never collides with MPT's API on 8080.
- Gated behind UPLOAD_TO_YOUTUBE=true (defaults to false for local inspection).
"""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from loguru import logger

from app.utils import file_security

YOUTUBE_UPLOAD_SCOPE = ["https://www.googleapis.com/auth/youtube.upload"]
YOUTUBE_CATEGORY_SCIENCE_TECH = "28"


def is_youtube_upload_enabled() -> bool:
    """Return True only when UPLOAD_TO_YOUTUBE=true is explicitly set."""
    return os.getenv("UPLOAD_TO_YOUTUBE", "false").strip().lower() == "true"


def get_youtube_service(state_dir: Path):
    """Authenticate with YouTube Data API v3 using Docker-safe OAuth on port 8081."""
    state_root = state_dir.resolve()
    client_secrets = Path(
        file_security.resolve_path_within_directory(
            str(state_root), str(state_root / "client_secrets.json"), require_file=False
        )
    )
    token_path = Path(
        file_security.resolve_path_within_directory(
            str(state_root), str(state_root / "token.json"), require_file=False
        )
    )

    if not client_secrets.exists():
        raise FileNotFoundError(
            f"Missing OAuth client secrets at {client_secrets}. Place client_secrets.json inside ./state/."
        )

    creds: Credentials | None = None
    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), YOUTUBE_UPLOAD_SCOPE)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                str(client_secrets), YOUTUBE_UPLOAD_SCOPE
            )
            creds = flow.run_local_server(
                host="localhost",
                bind_addr="0.0.0.0",
                port=8081,
                open_browser=False,
            )
        token_path.write_text(creds.to_json(), encoding="utf-8")

    return build("youtube", "v3", credentials=creds)


def upload_short(
    youtube_service,
    *,
    video_path: Path,
    title: str,
    description: str,
    tags: list[str],
    contains_synthetic_media: bool,
    publish_at_utc: dt.datetime,
) -> str:
    """Insert a scheduled YouTube Short with categoryId 28 and containsSyntheticMedia."""
    body = {
        "snippet": {
            "title": title[:55],
            "description": description,
            "tags": tags[:15],
            "categoryId": YOUTUBE_CATEGORY_SCIENCE_TECH,
        },
        "status": {
            "privacyStatus": "private",
            "publishAt": publish_at_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "selfDeclaredMadeForKids": False,
            "containsSyntheticMedia": bool(contains_synthetic_media),
        },
    }
    media = MediaFileUpload(str(video_path), chunksize=-1, resumable=True, mimetype="video/mp4")
    request = youtube_service.videos().insert(part="snippet,status", body=body, media_body=media)

    response = None
    while response is None:
        status, response = request.next_chunk()
        if status:
            logger.info(f"YouTube upload {video_path.name}: {int(status.progress() * 100)}%")
    return str(response.get("id", ""))


def upload_daily_batch(
    *,
    batch_items: list[dict],
    state_dir: Path,
    start_offset_hours: int = 1,
    stagger_hours: int = 4,
    force: bool = False,
) -> list[dict]:
    """Schedule daily Shorts staggered 4 hours apart in UTC when UPLOAD_TO_YOUTUBE=true or forced."""
    if not force and not is_youtube_upload_enabled():
        logger.info("UPLOAD_TO_YOUTUBE=false -> Skipping YouTube upload (dry/local mode).")
        return batch_items

    yt = get_youtube_service(state_dir)
    base_publish = dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=start_offset_hours)
    for idx, item in enumerate(batch_items):
        if item.get("uploaded_video_id"):
            continue
        scheduled = base_publish + dt.timedelta(hours=stagger_hours * idx)
        video_id = upload_short(
            yt,
            video_path=Path(item["output_mp4"]),
            title=item["title"],
            description=item["description"],
            tags=item["tags"],
            contains_synthetic_media=bool(item["contains_synthetic_media"]),
            publish_at_utc=scheduled,
        )
        item["uploaded_video_id"] = video_id
        item["publish_at"] = scheduled.strftime("%Y-%m-%dT%H:%M:%SZ")
        logger.success(
            f"Scheduled '{item['title']}' -> videoId={video_id}, publishAt={item['publish_at']}"
        )
    return batch_items
