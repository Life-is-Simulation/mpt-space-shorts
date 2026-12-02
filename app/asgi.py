"""Application implementation - ASGI."""

import math
import os
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger

from app.config import config
from app.controllers import base
from app.models.exception import HttpException
from app.router import root_api_router
from app.utils import utils


@asynccontextmanager
async def application_lifespan(_: FastAPI):
    """Centralize API startup recovery and shutdown logging."""
    logger.info("startup event")

    configured_api_key = config.app.get("api_key", "")
    if configured_api_key in (None, ""):
        logger.warning(
            "API key authentication is disabled; keep the API on a trusted network"
        )
    elif isinstance(configured_api_key, str):
        # Log only the protection scope; never log keys, lengths, or digests.
        logger.info("API key authentication is enabled for /api/v1 and /tasks")
    else:
        logger.error(
            "API key authentication is misconfigured: app.api_key must be a string"
        )

    # Cross-platform publishing runs on the current process thread pool and does not resume after restart.
    # On startup, mark active statuses in Redis that lost their worker process as failed so tasks can be deleted.
    from app.services import task as task_service

    task_service.recover_interrupted_cross_posts()

    # Redis queue entries persist across API restarts. No task_done callback
    # exists in the new process to dispatch them, so fill its worker slots now.
    from app.controllers.manager.redis_manager import RedisTaskManager
    from app.controllers.v1 import video as video_controller

    redis_task_manager = None
    if isinstance(video_controller.task_manager, RedisTaskManager):
        redis_task_manager = video_controller.task_manager
        redis_task_manager.resume_queued_tasks()
        redis_task_manager.start_queue_dispatcher()
    try:
        yield
    finally:
        if redis_task_manager is not None:
            redis_task_manager.stop_queue_dispatcher()
        logger.info("shutdown event")


def exception_handler(request: Request, e: HttpException):
    return JSONResponse(
        status_code=e.status_code,
        content=utils.get_response(e.status_code, e.data, e.message),
    )


def validation_exception_handler(request: Request, e: RequestValidationError):
    # Rejected inputs can contain NaN/Infinity, and custom validators attach
    # exception objects to ctx. Neither can be emitted by JSONResponse directly.
    errors = jsonable_encoder(
        e.errors(),
        custom_encoder={
            float: lambda value: value if math.isfinite(value) else str(value),
            Exception: str,
        },
    )
    # Describe the first rejected field instead of always claiming a missing
    # field: out-of-range values and malformed JSON are not "field required".
    message = "invalid request parameters"
    if errors and isinstance(errors[0], dict):
        location = ".".join(str(part) for part in errors[0].get("loc") or ())
        detail = errors[0].get("msg") or message
        message = f"{location}: {detail}" if location else str(detail)
    return JSONResponse(
        status_code=400,
        content=utils.get_response(status=400, data=errors, message=message),
    )


_DEFAULT_PORTS = {"http": 80, "https": 443}


def _normalize_allowed_origin(raw_origin: str) -> str | None:
    """Fold a configured origin into the canonical Origin header format sent by browsers.

    RFC 6454 defines the Origin header strictly as ``scheme://host[:port]`` with no path,
    no trailing slash, lowercase scheme and host, and default ports omitted. A value copied
    from a browser address bar like ``https://frontend.example/`` or with an explicit default
    port like ``https://frontend.example:443`` does not string-match ``https://frontend.example``
    sent by the browser, silently breaking the allowlist.

    Returns ``None`` when the input cannot match any Origin (missing scheme, non-http/https
    scheme, empty or whitespace host, malformed IPv6 literal, invalid or out-of-range port).
    Callers should discard and warn. Parse failures must return ``None`` rather than raising
    ``ValueError`` from ``urlsplit()`` during module import, which would prevent API startup.
    """

    if raw_origin == "*":
        return raw_origin

    try:
        parsed = urlsplit(raw_origin)
        scheme = parsed.scheme.lower()
        # Validate netloc when accessing hostname / port: urlsplit() raises on malformed IPv6
        # literals, and reading port raises on non-numeric or out-of-range (0-65535) ports.
        host = parsed.hostname
        port = parsed.port
    except ValueError:
        return None

    # Only http/https have browser Origin semantics and omittable default ports.
    if scheme not in _DEFAULT_PORTS or not host:
        return None
    if any(character.isspace() for character in host):
        return None

    # Lowercase explicitly instead of relying on urlsplit behavior across Python versions.
    host = host.lower()
    # Browsers keep brackets around IPv6 literals when serializing Origin; default ports like
    # ``:443``, ``:0443``, or ``:80`` must be collapsed so they match real frontend headers.
    if ":" in host:
        host = f"[{host}]"
    if port is None or port == _DEFAULT_PORTS[scheme]:
        return f"{scheme}://{host}"
    return f"{scheme}://{host}:{port}"


def parse_cors_allowed_origins(raw_origins: str | None) -> list[str]:
    """Parse the browser cross-origin allowlist.

    CORS only governs cross-origin JavaScript in browsers; it does not affect curl, Postman,
    n8n, or server-side SDKs. Returns an empty list when unconfigured (cross-origin disabled by
    default); users hosting a standalone web frontend can enable it via ``CORS_ALLOWED_ORIGINS``.

    Each entry is folded into canonical Origin header form so ``https://a.example/``,
    ``HTTPS://A.Example``, and ``https://a.example:443`` normalize identically. Invalid entries
    are discarded with a warning without aborting startup during module import.
    """

    if not raw_origins:
        return []

    # Strip whitespace around comma-separated items and ignore empty entries such as trailing commas
    # in ``https://a.example, https://b.example,`` that would never match an Origin header.
    origins: list[str] = []
    for candidate in raw_origins.split(","):
        item = candidate.strip()
        if not item:
            continue
        origin = _normalize_allowed_origin(item)
        if origin is None:
            logger.warning(
                f"ignoring configured CORS origin that cannot match a browser "
                f"Origin header: {item!r}"
            )
            continue
        if origin not in origins:
            origins.append(origin)
    return origins


def configure_cors(instance: FastAPI, allowed_origins: list[str]) -> None:
    """Configure CORS from an explicit allowlist; an empty list keeps the default same-origin policy."""

    if not allowed_origins:
        logger.info(
            "browser cross-origin API access is disabled; set "
            "CORS_ALLOWED_ORIGINS to enable trusted origins"
        )
        return

    allow_all_origins = "*" in allowed_origins
    configured_api_key = config.app.get("api_key", "")
    if allow_all_origins and configured_api_key in (None, ""):
        # ``*`` is an explicit compatibility mode so we do not refuse startup, but without API key
        # authentication any web page can call and read the API, so log an actionable warning.
        logger.warning(
            "CORS allows every browser origin while API key authentication is "
            "disabled; configure app.api_key or restrict CORS_ALLOWED_ORIGINS"
        )

    instance.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        # Starlette reflects arbitrary Origins when ``*`` and credentials are both enabled.
        # Wildcard mode does not need cookie auth so disable credentials; explicit origins keep
        # credentialed requests working for standalone web frontends.
        allow_credentials=not allow_all_origins,
        allow_methods=["*"],
        allow_headers=["*"],
        # Modern browsers send Private Network Access preflights when a remote HTTPS frontend
        # accesses a local or LAN API. Allow this only for exact allowlisted origins, not wildcard.
        allow_private_network=not allow_all_origins,
    )


def is_browser_origin_allowed(
    request: Request, allowed_origins: list[str]
) -> bool:
    """Determine whether the browser request Origin is same-origin or explicitly allowlisted."""

    origin = request.headers.get("origin")
    if not origin:
        # curl, Postman, n8n, and server SDKs normally omit Origin. Allow them so existing API
        # client contracts are not broken.
        return True
    if "*" in allowed_origins or origin in allowed_origins:
        return True

    # Browsers may also send Origin on same-origin POSTs. Compare scheme + authority only, ignoring
    # path and query; behind reverse proxies that do not forward public scheme/host, declare the
    # external origin in CORS_ALLOWED_ORIGINS rather than trusting forwarded headers.
    request_url = urlsplit(str(request.url))
    request_origin = f"{request_url.scheme}://{request_url.netloc}"
    return origin == request_origin


def configure_browser_access(instance: FastAPI, allowed_origins: list[str]) -> None:
    """Configure both server-side Origin protection and browser CORS response headers."""

    @instance.middleware("http")
    async def reject_untrusted_browser_origin(request: Request, call_next):
        """Actively reject untrusted browser origins, covering simple requests without CORS preflight."""

        if not is_browser_origin_allowed(request, allowed_origins):
            origin = request.headers.get("origin", "")
            logger.warning(
                f"blocked untrusted browser origin: method={request.method}, "
                f"path={request.url.path}, origin={origin}"
            )
            return JSONResponse(
                status_code=403,
                content=utils.get_response(
                    status=403,
                    message="cross-origin browser request is not allowed",
                ),
            )

        return await call_next(request)

    # Register CORS middleware last so it wraps the Origin guard: trusted preflights succeed
    # directly, untrusted preflights are rejected by CORS, and non-preflighted requests hit 403.
    configure_cors(instance, allowed_origins)


def get_application() -> FastAPI:
    """Initialize FastAPI application.

    Returns:
       FastAPI: Application object instance.

    """
    instance = FastAPI(
        title=config.project_name,
        description=config.project_description,
        version=config.project_version,
        debug=False,
        lifespan=application_lifespan,
    )
    instance.include_router(root_api_router)
    instance.add_exception_handler(HttpException, exception_handler)
    instance.add_exception_handler(RequestValidationError, validation_exception_handler)
    return instance


app = get_application()


@app.middleware("http")
async def protect_generated_task_files(request: Request, call_next):
    """Protect static task artifact routes against unauthenticated direct downloads.

    ``/tasks`` is mounted via StaticFiles and cannot reuse APIRouter dependencies,
    so this middleware invokes the same ``verify_token`` function. It passes through
    when ``api_key`` is not configured and leaves OPTIONS preflights to CORS middleware.
    """

    request_path = request.url.path
    is_task_file = request_path == "/tasks" or request_path.startswith("/tasks/")
    if is_task_file and request.method != "OPTIONS":
        try:
            base.verify_token(request)
        except HttpException as exception:
            return exception_handler(request, exception)

    return await call_next(request)


# Default to browser same-origin policy; allow cross-origin only when trusted origins are configured.
cors_allowed_origins = parse_cors_allowed_origins(
    os.getenv("CORS_ALLOWED_ORIGINS", "")
)
configure_browser_access(app, cors_allowed_origins)

task_dir = utils.task_dir()
app.mount("/tasks", StaticFiles(directory=task_dir, html=True), name="")

public_dir = utils.public_dir()
app.mount("/", StaticFiles(directory=public_dir, html=True), name="")
