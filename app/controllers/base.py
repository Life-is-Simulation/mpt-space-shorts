import os
import secrets
from typing import Annotated
from uuid import uuid4

from fastapi import Header, Request

from app.config import config
from app.models.exception import HttpException
from app.utils.logging_utils import redact_secrets as _redact_env_secrets

MAX_TASK_ID_LENGTH = 128


def redact_secrets(text: str) -> str:
    """Redact configured tokens, Cloudflare/Gemini keys, and Bearer headers from logs."""
    redacted = _redact_env_secrets(text)
    cfg_key = config.app.get("api_key", "")
    if isinstance(cfg_key, str) and cfg_key and len(cfg_key) >= 6:
        redacted = redacted.replace(cfg_key, "***REDACTED***")
    return redacted


def normalize_task_id(value: object) -> str:
    """Return a log-safe request ID, replacing invalid client input with a UUID."""
    if (
        not isinstance(value, str)
        or not value
        or len(value) > MAX_TASK_ID_LENGTH
        or not value.isprintable()
    ):
        return str(uuid4())
    return value


def get_task_id(request: Request) -> str:
    return normalize_task_id(request.headers.get("x-task-id"))


def get_api_key(request: Request):
    api_key = request.headers.get("x-api-key")
    return api_key


def get_api_key_values(request: Request) -> list[str]:
    """Return all API key / Bearer token header values for verification."""
    values: list[str] = []
    get_list = getattr(request.headers, "getlist", None)
    if callable(get_list):
        values.extend(v for v in get_list("x-api-key") if isinstance(v, str) and v)
        for auth in get_list("authorization"):
            if isinstance(auth, str) and auth.lower().startswith("bearer "):
                values.append(auth[7:].strip())
    else:
        api_key = get_api_key(request)
        if isinstance(api_key, str) and api_key:
            values.append(api_key)
        auth = request.headers.get("authorization")
        if isinstance(auth, str) and auth.lower().startswith("bearer "):
            values.append(auth[7:].strip())
    return values


def verify_token(
    request: Request,
    x_api_key: Annotated[str | None, Header(alias="x-api-key")] = None,
    authorization: Annotated[str | None, Header(alias="Authorization")] = None,
):
    """Enforce MPT_API_TOKEN (from .env) or config.app['api_key'] on all /api/v1/* routes."""
    env_token = os.getenv("MPT_API_TOKEN", "").strip()
    configured_key = env_token or config.app.get("api_key", "")
    if configured_key in (None, ""):
        return None

    # Must be a string; reject lists/numbers to avoid implicit conversion, without leaking the real key.
    if not isinstance(configured_key, str):
        raise HttpException(
            task_id=get_task_id(request),
            status_code=500,
            message="API authentication is misconfigured",
        )

    # Read Request headers directly rather than just FastAPI's header parameter so duplicate
    # headers with differing proxy precedence are strictly rejected.
    token_values = get_api_key_values(request)
    if not token_values and isinstance(x_api_key, str):
        token_values = [x_api_key]

    if len(token_values) != 1:
        raise HttpException(
            task_id=get_task_id(request),
            status_code=401,
            message="invalid API key",
        )

    # secrets.compare_digest supports ASCII only for str; encode as UTF-8 bytes
    # so constant-time comparison works cleanly on arbitrary untrusted headers.
    token = token_values[0]
    if not secrets.compare_digest(
        token.encode("utf-8"), configured_key.encode("utf-8")
    ):
        raise HttpException(
            task_id=get_task_id(request),
            status_code=401,
            message="invalid API key",
        )

    return None
