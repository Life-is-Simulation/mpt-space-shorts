import functools
import os
import re
import sys
import threading

from loguru import logger


PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
)
_PROJECT_ROOT_IN_MESSAGE_RE = re.compile(re.escape(PROJECT_ROOT) + r"(?![\w.\-])")
_BEARER_TOKEN_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]{6,}", re.IGNORECASE)
_SECRET_ENV_KEYS = (
    "GEMINI_API_KEY",
    "MPT_API_TOKEN",
    "CLOUDFLARE_API_TOKEN",
    "NANO_BANANA_API_KEY",
    "GROQ_API_KEY",
)


def redact_secrets(text: object) -> str:
    """Scrub configured API keys and Bearer credentials from log or error strings."""
    redacted = text if isinstance(text, str) else str(text)
    for env_name in _SECRET_ENV_KEYS:
        val = os.getenv(env_name, "").strip()
        if val and len(val) >= 6:
            redacted = redacted.replace(val, "***REDACTED***")
    return _BEARER_TOKEN_RE.sub(r"\1***REDACTED***", redacted)
LOG_RECORD_FORMAT = (
    "<green>{time:%Y-%m-%d %H:%M:%S}</> | "
    "<level>{level}</> | "
    '"{file.path}:{line}":<blue> {function}</> '
    "- <level>{message}</>\n"
)
# Loguru's default terminal handler at startup has ID 0. When WebUI reloads, only replace this
# base terminal sink; never call logger.remove() to clear all handlers, or temporary sinks
# used to collect WebUI logs for running tasks will also be removed.
_terminal_handler_id: int | None = 0
_terminal_handler_lock = threading.RLock()
LOG_LEVELS = ("TRACE", "DEBUG", "INFO", "SUCCESS", "WARNING", "ERROR", "CRITICAL")
# Replace only an immutable snapshot so logging threads do not acquire the config lock held by tasks.
_runtime_logging = ("DEBUG", False)


def get_logging_options() -> tuple[str, bool]:
    return _runtime_logging


def set_logging_options(level: str, log_requests: bool = False) -> None:
    """Adjust process-wide logging immediately without rebuilding handlers or interrupting running tasks."""
    global _runtime_logging
    level = str(level).strip().upper()
    if level not in LOG_LEVELS:
        raise ValueError(f"unsupported log level: {level}")
    if not isinstance(log_requests, bool):
        raise ValueError("log_requests must be a boolean")
    _runtime_logging = (level, log_requests)


def runtime_log_filter(record) -> bool:
    level, log_requests = _runtime_logging
    # Request tracing is an independent toggle so users can still enable diagnostics at ERROR level.
    if record["extra"].get("request_trace"):
        return log_requests
    return record["level"].no >= logger.level(level).no


# WebUI filters logs by task worker thread ID. Helper threads spawned by tasks for parallel
# downloads, clip encoding, and heartbeats have their own thread IDs and would otherwise be
# dropped, leaving the slowest stages silent in WebUI. Record a "helper thread -> parent thread"
# mapping so the log filter attributes helper logs back to their owning task.
_log_scope_roots: dict[int, int] = {}
_log_scope_lock = threading.Lock()


def log_scope_thread_id(thread_id: int | None = None) -> int:
    """Return the root thread ID of a thread's log scope, or its own ID if unbound."""
    if thread_id is None:
        thread_id = threading.get_ident()
    with _log_scope_lock:
        return _log_scope_roots.get(thread_id, thread_id)


def bind_log_scope(func):
    """
    Wrap a function to execute in another thread so its logs are attributed to the caller's thread.

    Must be called on the task thread submitting the work: the scope is captured at wrap time,
    so nested helper threads also roll up to the original task thread. Unbinds on completion
    because OS thread IDs are reused and stale mappings would attribute later unrelated logs.
    """
    root_thread_id = log_scope_thread_id()

    @functools.wraps(func)
    def run_in_log_scope(*args, **kwargs):
        thread_id = threading.get_ident()
        if thread_id == root_thread_id:
            return func(*args, **kwargs)

        with _log_scope_lock:
            previous_root = _log_scope_roots.get(thread_id)
            _log_scope_roots[thread_id] = root_thread_id
        try:
            return func(*args, **kwargs)
        finally:
            with _log_scope_lock:
                # Thread pools reuse threads: restore the prior binding instead of deleting
                # unconditionally, so nested wrappers do not clear an outer active scope early.
                if previous_root is None:
                    _log_scope_roots.pop(thread_id, None)
                else:
                    _log_scope_roots[thread_id] = previous_root

    return run_in_log_scope


def _project_relative_path(file_path):
    """
    Shorten an absolute path to a forward-slash project-relative path prefixed with ``./``.

    On Windows, the project may be launched from a mapped network drive or ``subst`` drive,
    leaving stack frame paths as ``X:\\MoneyPrinterTurbo\\...`` while ``PROJECT_ROOT`` resolves
    via ``realpath`` to ``C:\\...``. ``os.path.relpath`` then raises ``ValueError``, which if
    unhandled causes Loguru to drop the record and blank out terminal and WebUI logs. Fall back
    to the raw path in that case, and likewise for files outside ``PROJECT_ROOT``.
    """
    try:
        relative_path = os.path.relpath(file_path, PROJECT_ROOT)
    except ValueError:
        return file_path
    if relative_path == os.pardir or relative_path.startswith(os.pardir + os.sep):
        return file_path
    # Windows relpath uses backslashes; normalize to forward slashes for consistent cross-platform logs.
    return f"./{relative_path.replace(os.sep, '/')}"


def format_log_record(record):
    """
    Format terminal and WebUI logs consistently.

    Loguru passes the same record to multiple sinks. An earlier sink may already have converted
    the absolute path to a project-relative path, so handle both absolute paths and ``./`` paths.
    The WebUI sink disables colors while keeping timestamps, levels, locations, and messages identical.
    """
    file_path = record["file"].path
    if os.path.isabs(file_path):
        record["file"].path = _project_relative_path(file_path)

    # Log messages sometimes contain absolute paths to task files. Shorten them to project-relative
    # paths so WebUI and terminal do not show differing paths across entrypoints.
    # Replace only the exact project root path so sibling directories like `<root>-backup` or
    # `<root>2` are not mangled into `.-backup` or `.2`.
    record["message"] = redact_secrets(
        _PROJECT_ROOT_IN_MESSAGE_RE.sub(".", record["message"])
    )
    return LOG_RECORD_FORMAT


def force_utf8_console() -> None:
    """
    Switch stdout and stderr to UTF-8 before anything is logged or printed.

    When they go to a file or a pipe on Windows, as with
    ``webui.bat > webui.log 2>&1``, Python encodes them in the ANSI code page,
    such as cp1252 on English and cp936 on Chinese Windows. A log record with
    a character outside it (the circled digits of generate_video(), Chinese
    on cp1252, emoji on cp936) raises UnicodeEncodeError in the terminal sink,
    and Loguru drops the record and prints "Logging error in Loguru Handler"
    in its place. The CLI's final print() failed the same way after the video
    was written. Streams that cannot be switched, such as None under pythonw,
    are left as they are.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            continue


def configure_terminal_logger(sink, level: str, colorize: bool = True) -> int:
    """
    Safely replace the process-level terminal log handler while preserving task-specific handlers.

    Streamlit may re-run logger initialization on hot reload or cache invalidation. Removing
    only the tracked handler ID avoids interrupting WebUI logs written by background tasks.
    A lock protects ID updates when multiple browser sessions initialize concurrently.
    """
    global _terminal_handler_id

    set_logging_options(level, get_logging_options()[1])

    with _terminal_handler_lock:
        if _terminal_handler_id is not None:
            try:
                logger.remove(_terminal_handler_id)
            except ValueError:
                # Tests or external entrypoints may have already removed this handler;
                # continue creating the new terminal sink without disturbing other sinks.
                pass

        _terminal_handler_id = logger.add(
            sink,
            level=0,
            filter=runtime_log_filter,
            format=format_log_record,
            colorize=colorize,
        )
        return _terminal_handler_id
