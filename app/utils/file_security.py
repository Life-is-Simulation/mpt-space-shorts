import os
from pathlib import Path


def resolve_path_within_directory(
    base_dir: str,
    unsafe_path: str,
    *,
    require_file: bool = True,
) -> str:
    """Resolve unsafe_path and verify it stays strictly inside base_dir."""
    if not isinstance(unsafe_path, str) or not unsafe_path or "\x00" in unsafe_path:
        raise ValueError("empty or null-byte path is not allowed")

    base_resolved = Path(os.path.realpath(base_dir)).resolve()
    candidate = Path(unsafe_path)
    if not candidate.is_absolute():
        candidate = base_resolved / candidate

    resolved = Path(os.path.realpath(candidate)).resolve()
    if resolved != base_resolved and not resolved.is_relative_to(base_resolved):
        raise ValueError("path is outside the allowed directory")

    if require_file and not resolved.is_file():
        raise ValueError("file does not exist")

    return str(resolved)
