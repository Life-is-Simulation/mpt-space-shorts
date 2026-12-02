"""Arabic-script subtitle shaping adapter layer.

Arabic, Persian, Urdu, and other Arabic-script languages require contextual glyph selection,
ligatures, and right-to-left layout, as well as OpenType positioning for vowel marks.
Pillow only shapes text when built with Raqm, which is absent in common Windows installs,
causing disconnected letters, reversed order, and misplaced diacritics.

Here, subtitles containing Arabic script are measured and rendered by khatt (HarfBuzz shaping
+ FreeType rasterization bundled in the wheel without system library dependencies); khatt never
uses Pillow text layout, so results are identical regardless of Raqm and never double-shaped.
Other languages continue using MoviePy's native TextClip unchanged.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable

import khatt
from khatt.fonts import font_path as khatt_font_path
from khatt.video import TextClip as ShapedTextClip
from loguru import logger

# Unicode blocks for Arabic script: Basic, Supplement, Extended-A/B, and Presentation Forms-A/B
# (excluding U+FEFF BOM).
_ARABIC_SCRIPT_RANGES = (
    (0x0600, 0x06FF),
    (0x0750, 0x077F),
    (0x0870, 0x089F),
    (0x08A0, 0x08FF),
    (0xFB50, 0xFDFF),
    (0xFE70, 0xFEFC),
)

# Directional marks: invisible, controlling paragraph direction for a single line of text.
RLM = "‏"
LRM = "‎"

# Bundled fonts lack Arabic glyphs. Fall back to khatt's Noto Naskh Arabic (SIL OFL 1.1)
# when the selected font is missing glyphs; it covers Arabic, Persian, and Urdu.
FALLBACK_FONT = "noto-naskh"


def _is_arabic_char(char: str) -> bool:
    # Check only letters, marks, and symbols (L/M/S): Arabic comma, question mark, and
    # Arabic-Indic digits are shared with Thaana, Syriac, and N'Ko and are not sufficient.
    return unicodedata.category(char)[0] in "LMS" and any(
        start <= ord(char) <= end for start, end in _ARABIC_SCRIPT_RANGES
    )


def needs_shaping(text: str | None) -> bool:
    """Return whether the text contains Arabic-script characters requiring shaping."""
    return any(_is_arabic_char(char) for char in text or "")


def is_rtl_paragraph(text: str) -> bool:
    """Determine paragraph direction from the first strong directional character (Unicode Bidi P2/P3)."""
    for char in text:
        direction = unicodedata.bidirectional(char)
        if direction in ("R", "AL"):
            return True
        if direction == "L":
            return False
    return False


def direction_mark(text: str) -> str:
    """Return a directional mark matching the paragraph direction of ``text``.

    khatt treats each line as an independent paragraph and determines direction from its first
    strong character. Wrapped lines must preserve the original paragraph direction so lines
    starting with English or digits do not invert word order, so each line gets this prefix.
    """
    return RLM if is_rtl_paragraph(text) else LRM


def resolve_font(font_path: str, text: str) -> tuple[str, bool]:
    """Return the font file used to draw ``text`` and whether a fallback font was selected.

    Falls back only when the chosen font lacks Arabic-script glyphs; if only emoji or other
    characters are missing, keep the user's font and let khatt skip and warn as usual.
    """
    try:
        missing = khatt.missing_characters(text, font_path)
    except (KeyError, ValueError) as exc:
        # Keep subtitles readable even if the font file is missing or unreadable by khatt.
        logger.warning(f"cannot check subtitle font glyphs, using {FALLBACK_FONT}: {exc}")
        return str(khatt_font_path(FALLBACK_FONT)), True
    if any(_is_arabic_char(char) for char in missing):
        return str(khatt_font_path(FALLBACK_FONT)), True
    return font_path, False


def fallback_fonts(shaped_font: str, font_path: str) -> list[str]:
    """Return fallback fonts for characters in Arabic-script subtitles that ``shaped_font`` cannot draw.

    When falling back, characters absent from the fallback font (e.g., CJK after Arabic) are
    still drawn by the user's chosen font via khatt's per-run fallback without dropping glyphs.
    """
    if not font_path or shaped_font == font_path:
        return []
    try:
        khatt_font_path(font_path)
    except (KeyError, ValueError):
        return []  # Chosen font is unreadable; resolve_font already logged a warning.
    return [font_path]


def video_font(font_path: str, subtitles: Iterable[str]) -> str:
    """Select one consistent font for all Arabic-script subtitles in a video.

    Choosing per subtitle could flip between two fonts within the same video, so resolve once
    across all subtitles and emit fallback/skipped-character warnings at most once.
    """
    text = "".join(subtitle for subtitle in subtitles if needs_shaping(subtitle))
    if not text:
        return font_path
    font, fell_back = resolve_font(font_path, text)
    if fell_back:
        logger.warning(
            f"subtitle font has no Arabic-script glyphs, using {FALLBACK_FONT} "
            f"for Arabic-script subtitles: {font_path}"
        )
    skipped = khatt.missing_characters(
        text, font, fallback_fonts=fallback_fonts(font, font_path)
    )
    if skipped:
        # E.g. emoji missing from both the fallback font and the chosen font are skipped.
        logger.warning(
            "characters in Arabic-script subtitles that the subtitle font cannot "
            f"draw are skipped: {''.join(skipped[:20])}"
        )
    return font


def supports_text(font_path: str, text: str) -> bool:
    """Return whether the effective font(s) for ``text`` can draw every character in it."""
    font, _ = resolve_font(font_path, text)
    return not khatt.missing_characters(
        text, font, fallback_fonts=fallback_fonts(font, font_path)
    )


def text_width(
    text: str, font_path: str, font_size: int, fallbacks: Iterable[str] = ()
) -> int:
    """Measure shaped single-line text width in pixels; see :func:`fallback_fonts` for ``fallbacks``."""
    left, _, right, _ = khatt.text_bbox(
        text, font=font_path, size_px=int(font_size), fallback_fonts=list(fallbacks)
    )
    return right - left


def text_clip(native, *, shaped_font: str | None = None, **kwargs):
    """Create a subtitle TextClip: Arabic-script text is drawn with khatt, others use ``native``.

    ``native`` is the caller's MoviePy ``TextClip``; non-Arabic text is passed through verbatim.
    Other arguments match MoviePy 2.2 ``TextClip``. ``shaped_font`` is the primary font for
    Arabic-script text (see :func:`video_font`), defaulting to resolving from ``font`` and the
    text; characters it cannot draw fall back to ``font``.
    """
    text = kwargs.get("text")
    if not needs_shaping(text):
        return native(**kwargs)
    font = kwargs.get("font") or ""
    if shaped_font is None:
        shaped_font, _ = resolve_font(font, text)
    return ShapedTextClip(
        **{**kwargs, "font": shaped_font},
        fallback_fonts=fallback_fonts(shaped_font, font),
    )
