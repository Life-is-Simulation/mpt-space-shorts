import math
import os
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4

from loguru import logger

from app.utils import file_security, utils


# Streamlit allows large uploads by default, whereas BGM files are typically a few MB.
# Enforce an explicit server-side limit so API or WebUI does not write huge files to disk
# and impact video tasks running in the same process.
MAX_BGM_UPLOAD_BYTES = 30 * 1024 * 1024
_COPY_CHUNK_BYTES = 1024 * 1024
_INTERNAL_UPLOAD_PREFIX = ".bgm-upload-"
_WINDOWS_INVALID_FILENAME_CHARS = frozenset('<>:"|?*')
_WINDOWS_RESERVED_FILENAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"{prefix}{number}" for prefix in ("COM", "LPT") for number in range(1, 10)}
    # Win32 also treats Latin-1 superscripts ¹/²/³ as device numbers; handle them identically
    # to prevent COM¹.mp3 bypasses. Matches webui/Main.py download filename rules.
    | {f"{prefix}{number}" for prefix in ("COM", "LPT") for number in ("¹", "²", "³")}
)
# Filenames appear verbatim in logs, API responses, and WebUI, so beyond path separators and
# Win32 reserved names, reject all control and visual-spoofing characters. Previously only ord < 32
# (C0 controls) was blocked, missing the rest of the class:
# * C1 controls U+007F-U+009F: U+0085 renders as a newline in some log viewers, forging log lines.
# * Bidi controls U+200E/U+200F/U+202A-U+202E/U+2066-U+2069: U+202E reverses subsequent text so
#   "photo\u202egnp.mp3" looks like a different extension in Explorer and logs.
# * U+2028/U+2029 (Unicode line/paragraph separators) likewise inject visual line breaks.
# None of these can be typed in normal filename fields; matches normalize_task_id in
# app/controllers/base.py (which uses isprintable directly).
_UNSAFE_FILENAME_CHARACTERS = frozenset(
    chr(code)
    for code in (
        *range(0x00, 0x20),
        *range(0x7F, 0xA0),
        0x200E,
        0x200F,
        0x2028,
        0x2029,
        *range(0x202A, 0x202F),
        *range(0x2066, 0x206A),
    )
)
# MoviePy decodes BGM via FFmpeg, so restricting to MP3 is unnecessary. Allow mainstream
# audio-only extensions to prevent uploading video containers like MP4 as BGM.
# Serves as the single source of truth for the WebUI uploader as well.
SUPPORTED_BGM_EXTENSIONS = (
    ".mp3",
    ".m4a",
    ".aac",
    ".wav",
    ".flac",
    ".ogg",
    ".opus",
    ".wma",
)


class BgmUploadError(ValueError):
    """Raised when an uploaded file violates BGM safety or format requirements."""


class BgmServiceError(RuntimeError):
    """Raised on server-side execution failures such as missing FFmpeg or filesystem errors."""


def should_use_bgm(bgm_type: str | None, bgm_volume: float | None) -> bool:
    """
    Determine uniformly whether the current task needs any background music processing.

    Source-agnostic: when no source is selected or volume is invalid or <= 0, random, custom,
    Sonilo, and any future providers must skip file resolution, generation, and final mixing.
    """
    if not str(bgm_type or "").strip():
        return False
    try:
        normalized_volume = float(bgm_volume or 0)
    except (TypeError, ValueError):
        return False
    return math.isfinite(normalized_volume) and normalized_volume > 0


def uploaded_bgm_dir(create: bool = True) -> str:
    """
    Return the persistent directory for user-uploaded background music.

    Built-in songs remain in resource/songs as code assets; user uploads are runtime data and
    must live under the mounted Docker storage directory so they survive rebuilds cleanly.
    """
    return utils.storage_dir("bgm", create=create)


def _remove_staged_file(file_path: str) -> None:
    """Best-effort cleanup of staged upload temp files without masking caller exceptions."""
    if not file_path or not os.path.exists(file_path):
        return
    try:
        os.remove(file_path)
    except OSError as exc:
        # Staging files use a reserved prefix and never enter the BGM list; cleanup errors must
        # not mask a more specific validation error, but log the path and OS error for ops.
        logger.warning(
            f"failed to remove staged background music: path={file_path}, "
            f"error={str(exc)}"
        )


def sanitize_upload_filename(filename: str) -> str:
    """Extract a safe cross-platform audio filename and reject invalid names or extensions."""
    safe_name = (filename or "").replace("\\", "/").split("/")[-1].strip()
    if (
        not safe_name
        or safe_name in {".", ".."}
        or len(safe_name) > 255
        or any(character in _UNSAFE_FILENAME_CHARACTERS for character in safe_name)
        or any(character in _WINDOWS_INVALID_FILENAME_CHARS for character in safe_name)
        or safe_name.lower().startswith(_INTERNAL_UPLOAD_PREFIX)
    ):
        raise BgmUploadError("invalid background music filename")

    # Windows treats the stem before the first dot as a device name (e.g., CON.mp3, LPT1.wav).
    # Reject them early even though the server stores UUID keys so API behavior is consistent.
    windows_basename = safe_name.split(".", 1)[0].rstrip(" .").upper()
    if windows_basename in _WINDOWS_RESERVED_FILENAMES:
        raise BgmUploadError("invalid background music filename")
    if Path(safe_name).suffix.lower() not in SUPPORTED_BGM_EXTENSIONS:
        supported_formats = ", ".join(
            extension.removeprefix(".").upper()
            for extension in SUPPORTED_BGM_EXTENSIONS
        )
        raise BgmUploadError(
            f"unsupported background music format; supported formats: {supported_formats}"
        )
    return safe_name


# Decode errors are a few short lines, so the head of stderr is enough to tell
# that FFmpeg complained; the rest is read and dropped to keep the pipe moving.
_FFMPEG_STDERR_KEEP_BYTES = 4096
_FFMPEG_PIPE_CHUNK_BYTES = 4096


def _drain_stderr_head(stream: BinaryIO, head: bytearray) -> None:
    for chunk in iter(lambda: stream.read(_FFMPEG_PIPE_CHUNK_BYTES), b""):
        room = _FFMPEG_STDERR_KEEP_BYTES - len(head)
        if room > 0:
            head.extend(chunk[:room])


def _decode_first_audio_stream(
    command: list[str], timeout_seconds: int
) -> tuple[int, bool, bytes]:
    """
    Run the decode command and return exit code, whether at least one packet decoded, and stderr head.

    framecrc emits one line per packet, which can be huge for long audio; stream line-by-line
    recording only whether any packet appeared while letting FFmpeg run to completion so late
    decode errors are caught.
    """
    timed_out = threading.Event()
    stderr_head = bytearray()
    saw_packet = False
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    ) as process:

        def expire() -> None:
            # A timer that fires just after FFmpeg exits must not turn a
            # finished validation into a timeout.
            if process.poll() is None:
                timed_out.set()
                process.kill()

        drain = threading.Thread(
            target=_drain_stderr_head, args=(process.stderr, stderr_head), daemon=True
        )
        drain.start()
        timer = threading.Timer(timeout_seconds, expire)
        timer.start()
        try:
            for line in process.stdout:
                if not saw_packet and line.strip() and not line.startswith(b"#"):
                    saw_packet = True
            returncode = process.wait()
        except BaseException:
            process.kill()
            raise
        finally:
            timer.cancel()
            drain.join()
    if timed_out.is_set():
        raise subprocess.TimeoutExpired(command, timeout_seconds)
    return returncode, saw_packet, bytes(stderr_head)


def _validate_audio(file_path: str, timeout_seconds: int = 30) -> None:
    """
    Verify the file contains a fully decodable audio stream using only the project's FFmpeg.

    Portable FFmpeg via imageio-ffmpeg may not include FFprobe, so avoid adding another binary
    dependency. ``-map 0:a:0`` fails if no audio stream exists and ``-xerror`` treats decode
    errors as failures; full decoding also catches encrypted or random data matching sync headers.
    Files may carry attached streams like album art, but only the first audio stream is checked.
    """
    try:
        returncode, saw_packet, stderr_head = _decode_first_audio_stream(
            [
                utils.get_ffmpeg_binary(),
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                # Uploaded files must be self-contained media, not playlists
                # that cause validation/rendering to read adjacent files or URLs.
                "-protocol_whitelist",
                "file,pipe",
                "-format_whitelist",
                "mp3,mov,aac,wav,flac,ogg,asf",
                "-i",
                file_path,
                "-map",
                "0:a:0",
                # framecrc writes one stdout line per decoded packet, so a
                # header-only WAV produces none. -progress out_time_us is not
                # usable here: FFmpeg 6.1 reports 0 for clips under ~0.13 s.
                "-f",
                "framecrc",
                "-",
            ],
            timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        raise BgmServiceError("FFmpeg background music validation timed out") from exc
    except OSError as exc:
        raise BgmServiceError("failed to run FFmpeg for background music validation") from exc
    # FFmpeg 6.1 prints "Header missing" for a damaged MP3 yet exits 0 under
    # -xerror, and -v error leaves only decode errors on stderr, so any
    # stderr output fails validation as well.
    if returncode != 0 or stderr_head.strip():
        raise BgmUploadError("uploaded file must contain a decodable audio stream")
    if not saw_packet:
        raise BgmUploadError("uploaded file must contain nonempty decodable audio")


def validate_audio_file(file_path: str, timeout_seconds: int = 120) -> None:
    """
    Verify an audio file on disk can be decoded cleanly by the project's FFmpeg.

    Upload preflight normally takes at most 30s; Sonilo scores can be up to 6 minutes, so expose
    a configurable timeout. Depends only on FFmpeg, not FFprobe.
    """
    if not os.path.isfile(file_path) or os.path.getsize(file_path) <= 0:
        raise BgmUploadError("background music file is empty or missing")
    _validate_audio(file_path, timeout_seconds=timeout_seconds)


def _stage_bgm_upload(filename: str, source: BinaryIO) -> tuple[str, str, int]:
    """
    Stream upload data to a temp file in the target directory and return (safe_name, temp_path, bytes).

    WebUI upload preflight and final persistence must share identical chunking, size limits, and
    filename rules so the UI never displays ready only for submission to reject the file.
    Callers delete or atomically replace the temp file after audio probing.
    """
    safe_name = sanitize_upload_filename(filename)
    try:
        target_dir = uploaded_bgm_dir(create=True)
    except OSError as exc:
        raise BgmServiceError("failed to prepare background music storage") from exc
    temp_path = ""
    total_bytes = 0

    try:
        try:
            source.seek(0)
        except (AttributeError, OSError) as exc:
            raise BgmUploadError("background music upload is not seekable") from exc

        # Keep the original extension so FFmpeg picks the right demuxer for raw-stream formats
        # like ADTS AAC; keep the temp file in target_dir so os.replace stays atomic.
        descriptor, temp_path = tempfile.mkstemp(
            prefix=_INTERNAL_UPLOAD_PREFIX,
            suffix=Path(safe_name).suffix.lower(),
            dir=target_dir,
        )
        with os.fdopen(descriptor, "wb") as output:
            while True:
                chunk = source.read(_COPY_CHUNK_BYTES)
                if not chunk:
                    break
                if not isinstance(chunk, (bytes, bytearray, memoryview)):
                    raise BgmUploadError("background music upload must be binary")
                total_bytes += len(chunk)
                if total_bytes > MAX_BGM_UPLOAD_BYTES:
                    raise BgmUploadError("background music file exceeds the 30 MB limit")
                output.write(chunk)
            output.flush()
            os.fsync(output.fileno())

        if total_bytes == 0:
            raise BgmUploadError("background music file is empty")
        return safe_name, temp_path, total_bytes
    except Exception as exc:
        _remove_staged_file(temp_path)
        if isinstance(exc, BgmUploadError):
            raise
        if isinstance(exc, OSError):
            raise BgmServiceError("failed to stage background music upload") from exc
        raise
    finally:
        # Streamlit still uses the same UploadedFile for browser preview; rewind so playback or
        # final persistence does not read an empty stream after validation.
        try:
            source.seek(0)
        except (AttributeError, OSError):
            pass


def validate_bgm_upload(filename: str, source: BinaryIO) -> str:
    """Fully validate uploaded audio without persisting; used for WebUI preflight before showing ready."""
    safe_name, temp_path, total_bytes = _stage_bgm_upload(filename, source)
    try:
        _validate_audio(temp_path)
        logger.debug(
            f"background music upload validated: name={safe_name}, "
            f"size={total_bytes} bytes"
        )
        return safe_name
    finally:
        _remove_staged_file(temp_path)


def save_bgm_upload(filename: str, source: BinaryIO) -> str:
    """
    Save user-uploaded background music with chunked, size-limited atomic replacement.

    Supports both FastAPI UploadFile and Streamlit UploadedFile binary interfaces. Writes and
    validates a same-directory temp file before os.replace so interrupted uploads never leave
    partial files and identical filenames get unique UUID keys, keeping queued tasks immutable.
    """
    safe_name, temp_path, total_bytes = _stage_bgm_upload(filename, source)
    stored_name = f"{uuid4().hex}{Path(safe_name).suffix.lower()}"
    target_path = os.path.join(os.path.dirname(temp_path), stored_name)

    try:
        _validate_audio(temp_path)
        try:
            os.replace(temp_path, target_path)
        except OSError as exc:
            raise BgmServiceError("failed to persist background music upload") from exc
        temp_path = ""
        logger.info(
            f"background music uploaded: original_name={safe_name}, "
            f"stored_name={stored_name}, size={total_bytes} bytes"
        )
        return stored_name
    finally:
        _remove_staged_file(temp_path)


def _list_bgm_files(directories: tuple[str, ...]) -> list[str]:
    """Enumerate safe and supported BGM files in directory priority order."""
    files_by_name: dict[str, str] = {}
    for directory in directories:
        if not os.path.isdir(directory):
            continue
        for name in sorted(os.listdir(directory), key=str.lower):
            # Upload preflight and final save briefly create temp files in the same directory;
            # exclude them so unvalidated files are never picked by random BGM selection.
            if name.startswith(_INTERNAL_UPLOAD_PREFIX):
                continue
            if Path(name).suffix.lower() not in SUPPORTED_BGM_EXTENSIONS:
                continue
            file_path = os.path.join(directory, name)
            try:
                # Validate resolved path during listing too, preventing symlinked audio files
                # inside allowed dirs from escaping to arbitrary external paths via MoviePy.
                resolved_path = file_security.resolve_path_within_directory(
                    directory, file_path
                )
            except ValueError as exc:
                logger.warning(
                    f"skip unsafe background music file: name={name}, error={str(exc)}"
                )
                continue
            files_by_name[name] = resolved_path
    return [files_by_name[name] for name in sorted(files_by_name, key=str.lower)]


def list_builtin_bgm_files() -> list[str]:
    """
    List built-in background music distributed with the project.

    WebUI preset songs and settings preset import/export use only this list so saved filenames
    remain portable across devices; user uploads are managed under custom music.
    """
    return _list_bgm_files((utils.song_dir(),))


def list_bgm_files() -> list[str]:
    """List available uploaded and built-in BGM files, preferring uploads on name collisions."""
    return _list_bgm_files((utils.song_dir(), uploaded_bgm_dir(create=True)))


def resolve_builtin_bgm_file(unsafe_path: str) -> str:
    """Resolve a built-in BGM by filename, rejecting paths, unknown names, and user uploads."""
    if not unsafe_path:
        raise ValueError("background music filename is required")

    filename = str(unsafe_path)
    if filename != os.path.basename(filename):
        raise ValueError("preset background music must use a filename")

    files_by_name = {
        os.path.basename(file_path): file_path for file_path in list_builtin_bgm_files()
    }
    if filename not in files_by_name:
        raise ValueError("preset background music is not available")
    return files_by_name[filename]


def resolve_bgm_file(unsafe_path: str) -> str:
    """
    Resolve a BGM file across user uploads and built-in songs, rejecting outside paths and
    stale upload staging files.

    Matches user directory first while preserving legacy `output000.mp3`, allowlisted absolute
    paths, and `./resource/songs/output000.mp3`. New uploads use UUIDs so collisions do not happen.
    """
    if (
        not unsafe_path
        or Path(unsafe_path).suffix.lower() not in SUPPORTED_BGM_EXTENSIONS
    ):
        raise ValueError("unsupported background music path")
    if os.path.basename(str(unsafe_path)).lower().startswith(_INTERNAL_UPLOAD_PREFIX):
        # Upload preflight and final save briefly create ``.bgm-upload-`` staging files with valid
        # audio extensions. ``_list_bgm_files`` excludes them from random BGM; enforce the same rule
        # here (case-insensitively like Windows/macOS) so API/CLI cannot select an incomplete file.
        raise ValueError("background music upload staging files are not selectable")

    candidates = [unsafe_path]
    if not os.path.isabs(unsafe_path):
        candidates.append(os.path.join(utils.root_dir(), unsafe_path))

    last_error = ValueError("background music file does not exist")
    for directory in (uploaded_bgm_dir(create=True), utils.song_dir()):
        for candidate in candidates:
            try:
                return file_security.resolve_path_within_directory(directory, candidate)
            except ValueError as exc:
                last_error = exc
    raise ValueError(str(last_error)) from last_error
