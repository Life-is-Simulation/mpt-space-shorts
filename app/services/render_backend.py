"""Video rendering backend interface.

Task orchestration interacts with rendering solely through the two methods here. The default
implementation delegates directly to the MoviePy code in `app.services.video`, preserving exact
prior behavior; backend discovery, per-request selection, and third-party backends are left
for future changes.
"""

from typing import Callable, Protocol

from app.models.schema import (
    VideoAspect,
    VideoConcatMode,
    VideoFitMode,
    VideoParams,
    VideoTransitionMode,
)
from app.services import video


class RenderBackend(Protocol):
    """Rendering entrypoint required by `task.py`.

    Implementations must preserve progress callback, batch source accounting, and BGM result
    semantics: `combine_videos` reports clip progress via `progress_callback` and populates
    caller-provided `source_usage` / `used_video_paths`; `generate_video` returns only whether
    BGM mixing succeeded.
    """

    def combine_videos(
        self,
        combined_video_path: str,
        video_paths: list[str],
        audio_file: str,
        video_aspect: VideoAspect = VideoAspect.portrait,
        video_concat_mode: VideoConcatMode = VideoConcatMode.random,
        video_transition_mode: VideoTransitionMode = None,
        max_clip_duration: int = 5,
        threads: int = 2,
        clip_speed: float = 1.0,
        video_fit_mode: VideoFitMode = VideoFitMode.cover,
        source_usage: dict[str, int] | None = None,
        source_groups: dict[str, str] | None = None,
        used_video_paths: list[str] | None = None,
        progress_callback: Callable[[float], None] | None = None,
    ) -> str: ...

    def generate_video(
        self,
        video_path: str,
        audio_path: str,
        subtitle_path: str,
        output_file: str,
        params: VideoParams,
        bgm_file_override: str | None = None,
    ) -> bool: ...


class LocalMoviePyBackend:
    """Default implementation: delegates verbatim to the existing MoviePy rendering functions.

    Intentionally passes arguments through unchanged so omitted optional parameters are not
    filled with defaults before reaching `video`, keeping parameter combinations identical.
    """

    def combine_videos(self, *args, **kwargs) -> str:
        return video.combine_videos(*args, **kwargs)

    def generate_video(self, *args, **kwargs) -> bool:
        return video.generate_video(*args, **kwargs)
