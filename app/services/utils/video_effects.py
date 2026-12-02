import numpy as np
from moviepy import Clip, CompositeVideoClip, vfx
from moviepy.tools import compute_position
from PIL import Image


def _compose_layer_in_box(layer_clip, frame: np.ndarray, t: float) -> None:
    """
    Draw one layer onto an opaque RGB frame in place, as VideoClip.compose_on does.

    For a layer with transparency, MoviePy converts the whole frame to RGBA,
    pastes the layer onto a transparent canvas of the same size and
    alpha-composites the two. Transparent pixels leave the frame unchanged, so
    blending only the box that the layer covers gives the same pixels. For a
    subtitle line that box is a small part of the frame.
    """
    clip_time = t - layer_clip.start
    color = np.asarray(layer_clip.get_frame(clip_time), dtype=np.uint8)
    height, width = color.shape[:2]
    frame_height, frame_width = frame.shape[:2]
    x, y = compute_position(
        (width, height),
        (frame_width, frame_height),
        layer_clip.pos(clip_time),
        layer_clip.relative_pos,
    )
    left, top = max(x, 0), max(y, 0)
    right, bottom = min(x + width, frame_width), min(y + height, frame_height)
    if left >= right or top >= bottom:
        return
    if layer_clip.mask is None and color.ndim == 3 and color.shape[2] == 3:
        frame[top:bottom, left:right] = color[top - y : bottom - y, left - x : right - x]
        return

    layer = Image.fromarray(color)
    if layer_clip.mask is not None:
        mask = Image.fromarray(
            (layer_clip.mask.get_frame(clip_time) * 255).astype("uint8")
        ).convert("L")
        if mask.size != layer.size:
            # Like MoviePy, align the mask at the top left, then crop it or
            # fill the rest with transparency.
            fitted_mask = Image.new("L", layer.size, 0)
            fitted_mask.paste(mask, (0, 0))
            mask = fitted_mask
        layer = layer.convert("RGBA")
        layer.putalpha(mask)
    layer = layer.crop((left - x, top - y, right - x, bottom - y))
    if layer.mode == "RGBA":
        region = Image.fromarray(frame[top:bottom, left:right]).convert("RGBA")
        layer = Image.alpha_composite(region, layer)
    frame[top:bottom, left:right] = np.asarray(layer.convert("RGB"))


class OpaqueCompositeVideoClip(CompositeVideoClip):
    """
    CompositeVideoClip on an opaque background color that draws each layer in its box.

    The constructor is CompositeVideoClip's, so size, duration, layer order and
    closing stay the same, and the frames are identical. MoviePy builds every
    frame from a ColorClip of the background color, held as an int64 array that
    it converts to uint8 for each frame, and alpha-composites every transparent
    layer over the full frame. Here the frame starts as a uint8 array of the
    background color and each layer touches only the pixels it covers.
    """

    def __init__(self, clips, size=None, bg_color=(0, 0, 0)):
        super().__init__(clips, size=size, bg_color=bg_color)

    def frame_function(self, t):
        width, height = self.size
        # Broadcasting the 3-value color straight into the frame makes NumPy
        # write 3 bytes at a time, about 9 ms for a 1080x1920 frame. Filling one
        # row and copying it into every line gives the same pixels in under 1 ms.
        row = np.empty((width, 3), dtype=np.uint8)
        row[:] = self.bg_color
        frame = np.empty((height, width, 3), dtype=np.uint8)
        frame[:] = row
        for layer_clip in self.playing_clips(t):
            _compose_layer_in_box(layer_clip, frame, t)
        return frame


# FadeIn
def fadein_transition(clip: Clip, t: float) -> Clip:
    return clip.with_effects([vfx.FadeIn(t)])


# FadeOut
def fadeout_transition(clip: Clip, t: float) -> Clip:
    return clip.with_effects([vfx.FadeOut(t)])


# SlideIn
def slidein_transition(clip: Clip, t: float, side: str) -> Clip:
    width, height = clip.size

    # MoviePy's built-in SlideIn is unreliable for full-screen clips in this pipeline and can
    # appear as a near no-op visually. Use an explicit black canvas + position animation so the
    # transition is clearly visible and predictable.
    def position(current_time: float):
        progress = min(max(current_time / max(t, 0.001), 0), 1)

        if side == "left":
            return (-width + width * progress, 0)
        if side == "right":
            return (width - width * progress, 0)
        if side == "top":
            return (0, -height + height * progress)
        if side == "bottom":
            return (0, height - height * progress)
        return (0, 0)

    moving_clip = clip.with_position(position)
    # The composite's own black background is the canvas the clip slides over.
    # It is opaque, so MoviePy does not build and encode a full-frame
    # transparency mask for every frame.
    return OpaqueCompositeVideoClip(
        [moving_clip], size=(width, height)
    ).with_duration(clip.duration)


# SlideOut
def slideout_transition(clip: Clip, t: float, side: str) -> Clip:
    width, height = clip.size
    transition_duration = min(t, clip.duration)
    transition_start = max(clip.duration - transition_duration, 0)

    # Similarly replace SlideOut with explicit positioning so clips slide out reliably at the end.
    def position(current_time: float):
        if current_time <= transition_start:
            return (0, 0)

        progress = min(
            max((current_time - transition_start) / max(transition_duration, 0.001), 0), 1
        )

        if side == "left":
            return (-width * progress, 0)
        if side == "right":
            return (width * progress, 0)
        if side == "top":
            return (0, -height * progress)
        if side == "bottom":
            return (0, height * progress)
        return (0, 0)

    moving_clip = clip.with_position(position)
    return OpaqueCompositeVideoClip(
        [moving_clip], size=(width, height)
    ).with_duration(clip.duration)


# Keep the original 20% zoom range so even ~3-second clips have a clear Ken Burns motion.
# Stability is ensured by subpixel center sampling below rather than reducing the zoom range.
_ZOOM_MAX_SCALE = 1.2


def _zoom_frame(frame: np.ndarray, scale_factor: float) -> np.ndarray:
    """Zoom smoothly without black borders using subpixel center cropping.

    Do not round crop width/height to integers first: as the scale changes continuously, integer
    bounds jump in uneven steps and flip half-pixel sampling parity on odd/even sizes, causing
    visible jitter. Pillow's EXTENT transform accepts float bounds directly onto a fixed output
    canvas, keeping all edges symmetric around a single float center across the whole clip.
    """
    if scale_factor <= 0:
        raise ValueError("scale_factor must be greater than zero")

    # Return the original frame at 1x scale to avoid unnecessary resampling blur on the first frame.
    if abs(scale_factor - 1.0) < 1e-9:
        return frame

    height, width = frame.shape[:2]
    crop_width = width / scale_factor
    crop_height = height / scale_factor
    left = (width - crop_width) / 2
    top = (height - crop_height) / 2
    right = left + crop_width
    bottom = top + crop_height

    image = Image.fromarray(frame)
    transformed = image.transform(
        (width, height),
        Image.Transform.EXTENT,
        (left, top, right, bottom),
        # Frame-to-frame consistency matters most for continuous video zoom. BICUBIC/LANCZOS are
        # sharper per frame but cause ringing and shimmer as high-frequency textures cross sample
        # boundaries; BILINEAR trades slight sharpness for much steadier motion.
        resample=Image.Resampling.BILINEAR,
    )
    return np.asarray(transformed)


def zoomin_transition(clip: Clip, t: float) -> Clip:
    """Smoothly zoom in from 1.0x to 1.2x over the full duration of the clip."""
    # Keep `t` for signature compatibility with other transitions; zoom spans the whole clip
    # because stopping early would leave static or low-motion footage abruptly frozen.
    _ = t
    duration = max(clip.duration, 0.001)

    def scale_effect(get_frame, current_time: float):
        progress = min(max(current_time / duration, 0), 1)
        scale_factor = 1 + (_ZOOM_MAX_SCALE - 1) * progress
        return _zoom_frame(get_frame(current_time), scale_factor)

    return clip.transform(scale_effect, apply_to=["mask"])


def zoomout_transition(clip: Clip, t: float) -> Clip:
    """Smoothly zoom out from 1.2x to 1.0x over the full duration of the clip."""
    # Keep `t` for signature compatibility with zoomin_transition and other transitions.
    _ = t
    duration = max(clip.duration, 0.001)

    def scale_effect(get_frame, current_time: float):
        progress = min(max(current_time / duration, 0), 1)
        scale_factor = _ZOOM_MAX_SCALE - (_ZOOM_MAX_SCALE - 1) * progress
        return _zoom_frame(get_frame(current_time), scale_factor)

    return clip.transform(scale_effect, apply_to=["mask"])
