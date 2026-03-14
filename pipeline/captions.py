"""
captions.py — TikTok-style word-by-word captions.

FIXES vs previous version:
1. NO more white "ghost" line showing the full phrase — removed entirely.
   Only the active word shows (yellow, uppercase, centered).
2. Confidence threshold raised: words below 0.65 confidence are skipped.
   No more "sticksie" hallucinations from Darija words Whisper isn't sure about.
3. Bold font: uses Impact on Windows, falls back to bundled Poppins-Bold.
   Text is uppercase, large, with heavy black outline — proper TikTok style.
"""

import subprocess
import os
import json
import platform
from typing import List, Optional
from dataclasses import dataclass
from pathlib import Path

from .transcribe import Word, build_caption_groups


# ── Confidence Filter ─────────────────────────────────────────────────────────
# Whisper returns a probability per word. Below this threshold = skip the word.
# 0.65 removes most hallucinations while keeping clear speech.
# Raise to 0.75+ if you still see wrong words. Lower to 0.5 to show more.
CONFIDENCE_THRESHOLD = 0.75


# ── Font Detection ────────────────────────────────────────────────────────────

def find_best_font() -> Optional[str]:
    """
    Find the best bold font available on the current system.
    Priority: Impact (Windows) > Arial Black > bundled Poppins-Bold
    Impact is the classic caption font — heavy, condensed, readable on video.
    """
    system = platform.system()

    # Windows font paths
    if system == "Windows":
        candidates = [
            r"C:\Windows\Fonts\impact.ttf",       # Impact — classic
            r"C:\Windows\Fonts\ariblk.ttf",        # Arial Black
            r"C:\Windows\Fonts\arialbd.ttf",       # Arial Bold
            r"C:\Windows\Fonts\calibrib.ttf",      # Calibri Bold
            r"C:\Windows\Fonts\verdanab.ttf",      # Verdana Bold
        ]
        for path in candidates:
            if os.path.exists(path):
                return path

    # Mac font paths
    elif system == "Darwin":
        candidates = [
            "/Library/Fonts/Impact.ttf",
            "/System/Library/Fonts/Supplemental/Impact.ttf",
            "/Library/Fonts/Arial Black.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
        for path in candidates:
            if os.path.exists(path):
                return path

    # Linux
    else:
        candidates = [
            "/usr/share/fonts/truetype/msttcorefonts/Impact.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf",
        ]
        for path in candidates:
            if os.path.exists(path):
                return path

    # Last resort: bundled Poppins-Bold shipped with the app
    bundled = os.path.join(os.path.dirname(__file__), "..", "fonts", "Poppins-Bold.ttf")
    bundled = os.path.normpath(bundled)
    if os.path.exists(bundled):
        return bundled

    return None  # FFmpeg default


# ── Style ─────────────────────────────────────────────────────────────────────

@dataclass
class CaptionStyle:
    font_size: int = 80
    outline_width: int = 6           # Heavy black outline for readability
    position_y_ratio: float = 0.78   # Lower third
    font_path: Optional[str] = None  # Auto-detected if None


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_video_dimensions(video_path: str):
    cmd = ["ffprobe", "-v", "quiet", "-print_format", "json",
           "-show_streams", video_path]
    result = subprocess.run(cmd, capture_output=True, text=True)
    data = json.loads(result.stdout)
    for stream in data.get("streams", []):
        if stream.get("codec_type") == "video":
            return stream["width"], stream["height"]
    return 1920, 1080


def escape_ffmpeg(text: str) -> str:
    """Escape text for FFmpeg drawtext filter."""
    text = text.replace("\\", "\\\\")
    text = text.replace("'", "\u2019")   # Curly apostrophe — safe in drawtext
    text = text.replace(":", "\\:")
    text = text.replace("%", "\\%")
    text = text.replace("[", "\\[")
    text = text.replace("]", "\\]")
    text = text.replace(",", "\\,")
    text = text.replace(";", "\\;")
    return text


def filter_low_confidence(words: List[Word], threshold: float = CONFIDENCE_THRESHOLD) -> List[Word]:
    """
    Remove words Whisper wasn't confident about.
    This eliminates hallucinations like "sticksie" for Darija words.
    """
    kept = [w for w in words if w.confidence >= threshold]
    skipped = len(words) - len(kept)
    if skipped > 0:
        print(f"[captions] Skipped {skipped} low-confidence words (threshold: {threshold})")
    return kept


# ── Caption Filter Builder ────────────────────────────────────────────────────

def build_caption_filters(
    caption_groups: List[List[Word]],
    height: int,
    style: CaptionStyle,
) -> List[str]:
    """
    Build FFmpeg drawtext filters — ONE filter per word.

    Each word appears as:
      - Uppercase
      - Yellow (#FFE600 — slightly warm, more vivid than pure yellow)
      - Heavy black outline (6px)
      - Centered
      - Only visible during its own timestamp window

    NO ghost/preview line. NO white background text. Just the active word.
    This is the style you like — only the yellow word, nothing else.
    """
    filters = []

    font_size = style.font_size
    # Scale to resolution
    if height <= 720:
        font_size = int(font_size * 0.75)
    elif height >= 2160:
        font_size = int(font_size * 1.6)

    y_pos = int(height * style.position_y_ratio)

    font_arg = ""
    if style.font_path and os.path.exists(style.font_path):
        # Escape backslashes and colons in Windows paths
        safe_path = style.font_path.replace("\\", "/").replace(":", "\\:")
        font_arg = f":fontfile='{safe_path}'"

    for group in caption_groups:
        for word in group:
            word_text = escape_ffmpeg(word.text.strip().upper())
            if not word_text:
                continue

            f = (
                f"drawtext="
                f"text='{word_text}'"
                f":fontsize={font_size}"
                f"{font_arg}"
                f":fontcolor=FFE600"          # Warm yellow
                f":borderw={style.outline_width}"
                f":bordercolor=000000"
                f":x=(w-text_w)/2"
                f":y={y_pos}"
                f":enable='between(t,{word.start:.3f},{word.end:.3f})'"
            )
            filters.append(f)

    return filters


# ── Main Entry Point ──────────────────────────────────────────────────────────

def burn_captions(
    input_path: str,
    output_path: str,
    words: List[Word],
    style: Optional[CaptionStyle] = None,
    progress_callback=None,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
) -> bool:
    """
    Burn word-by-word captions into video.
    - Filters out low-confidence words (Darija/unclear speech)
    - Shows only the active word in yellow (no ghost line)
    - Uses Impact/bold font
    """
    if style is None:
        style = CaptionStyle()

    # Auto-detect font if not set
    if style.font_path is None:
        style.font_path = find_best_font()
        if style.font_path and progress_callback:
            progress_callback(f"Using font: {os.path.basename(style.font_path)}")

    # Filter low-confidence words
    confident_words = filter_low_confidence(words, confidence_threshold)

    if not confident_words:
        if progress_callback:
            progress_callback("No high-confidence words — copying without captions")
        cmd = ["ffmpeg", "-y", "-i", input_path, "-c", "copy", output_path]
        subprocess.run(cmd, capture_output=True)
        return True

    if progress_callback:
        progress_callback(f"Burning {len(confident_words)} captions...")

    width, height = get_video_dimensions(input_path)

    # Group into 1-word chunks for the yellow-word-at-a-time style
    # Using max_words=1 means each word appears solo — cleanest look
    caption_groups = build_caption_groups(
        confident_words,
        max_words=1,      # One word at a time = cleanest TikTok style
        max_duration=1.5,
    )

    filters = build_caption_filters(caption_groups, height, style)

    if not filters:
        cmd = ["ffmpeg", "-y", "-i", input_path, "-c", "copy", output_path]
        subprocess.run(cmd, capture_output=True)
        return True

    filter_chain = ",".join(filters)

    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-vf", filter_chain,
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "18",
        "-c:a", "copy",
        output_path
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"[captions] FFmpeg error:\n{result.stderr[-600:]}")
        # Fallback: no captions
        cmd = ["ffmpeg", "-y", "-i", input_path, "-c", "copy", output_path]
        subprocess.run(cmd, capture_output=True)
        return False

    return True
