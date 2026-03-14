"""
render.py — Video assembly with guaranteed audio/video sync.

ROOT CAUSE OF OLD SYNC BUG:
  The `select` filter resets PTS with setpts=N/FRAME_RATE/TB which can
  drift when audio and video have different sample rates or frame counts.

FIX:
  Use FFmpeg's concat demuxer with individual trim+setpts per segment.
  Each segment is trimmed precisely, PTS reset to 0 before concat.
  Audio uses atrim+asetpts matching exactly the video trim window.
  This guarantees A/V sync across all segments.
"""

import subprocess
import os
import tempfile
import json
import shutil
from typing import List, Optional
from pathlib import Path

from .silence import Segment


def get_video_info(video_path: str):
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_streams", "-show_format", video_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    data = json.loads(result.stdout)

    width, height, fps = 1920, 1080, 30.0
    duration = float(data["format"]["duration"])

    for stream in data.get("streams", []):
        if stream.get("codec_type") == "video":
            width = stream.get("width", 1920)
            height = stream.get("height", 1080)
            fps_str = stream.get("r_frame_rate", "30/1")
            if "/" in fps_str:
                n, d = fps_str.split("/")
                fps = float(n) / float(d) if float(d) != 0 else 30.0
            break

    return width, height, fps, duration


def cut_and_concat(
    input_path: str,
    keep_segments: List[Segment],
    output_path: str,
    progress_callback=None,
) -> bool:
    """
    Cut video to keep_segments with guaranteed A/V sync.

    Strategy: build a filter_complex that trims each segment individually,
    resets PTS to 0, then concatenates. Audio and video trimmed with the
    EXACT same timestamps so they can never drift apart.
    """
    if not keep_segments:
        return False

    if progress_callback:
        progress_callback("Cutting boring segments (sync-safe method)...")

    n = len(keep_segments)

    # Build filter_complex with one trim per segment
    filter_parts = []
    v_labels = []
    a_labels = []

    for i, seg in enumerate(keep_segments):
        start = f"{seg.start:.6f}"
        end = f"{seg.end:.6f}"

        # Video trim: trim, reset PTS
        filter_parts.append(
            f"[0:v]trim=start={start}:end={end},setpts=PTS-STARTPTS[v{i}]"
        )
        # Audio trim: atrim, reset PTS — MUST use exact same timestamps
        filter_parts.append(
            f"[0:a]atrim=start={start}:end={end},asetpts=PTS-STARTPTS[a{i}]"
        )
        v_labels.append(f"[v{i}]")
        a_labels.append(f"[a{i}]")

    # Concat all segments
    concat_inputs = "".join(f"{v}{a}" for v, a in zip(v_labels, a_labels))
    filter_parts.append(
        f"{concat_inputs}concat=n={n}:v=1:a=1[vout][aout]"
    )

    filter_complex = ";".join(filter_parts)

    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-filter_complex", filter_complex,
        "-map", "[vout]",
        "-map", "[aout]",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "18",
        "-c:a", "aac",
        "-b:a", "192k",
        "-movflags", "+faststart",
        output_path
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"[render] Cut error:\n{result.stderr[-800:]}")
        return False

    return True


def retime_timestamps(timestamps: List[float], keep_segments: List[Segment]) -> List[float]:
    """Map original timestamps → new timeline (after cuts)."""
    retimed = []
    for ts in timestamps:
        accumulated = 0.0
        for seg in keep_segments:
            if seg.start <= ts <= seg.end:
                retimed.append(accumulated + (ts - seg.start))
                break
            accumulated += seg.duration
    return retimed


def retime_words(words, keep_segments: List[Segment]):
    """Retime word timestamps to match the new cut timeline."""
    from .transcribe import Word
    retimed = []
    for word in words:
        accumulated = 0.0
        for seg in keep_segments:
            if seg.start <= word.start <= seg.end:
                new_start = accumulated + (word.start - seg.start)
                new_end = accumulated + (word.end - seg.start)
                retimed.append(Word(word.text, new_start, new_end, word.confidence))
                break
            accumulated += seg.duration
    return retimed


def process_clip(
    input_path: str,
    output_dir: str,
    keep_segments: List[Segment],
    words: list,
    hype_timestamps: List[float],
    progress_callback=None,
    caption_confidence: float = 0.65,
) -> tuple:
    """
    Full single-clip pipeline:
      1. Cut boring segments (sync-safe)
      2. Apply zoom on hype moments
      3. Export _clean.mp4
      4. Burn captions → export _captions.mp4

    Returns (clean_path, captions_path)
    """
    from .zoom import build_zoom_events, apply_zooms_ffmpeg
    from .captions import burn_captions, CaptionStyle

    stem = Path(input_path).stem
    os.makedirs(output_dir, exist_ok=True)

    tmp_dir = tempfile.mkdtemp(prefix="clipproc_")
    cut_path    = os.path.join(tmp_dir, f"{stem}_cut.mp4")
    zoomed_path = os.path.join(tmp_dir, f"{stem}_zoomed.mp4")
    clean_out   = os.path.join(output_dir, f"{stem}_clean.mp4")
    captions_out = os.path.join(output_dir, f"{stem}_captions.mp4")

    try:
        # ── Step 1: Cut ──────────────────────────────────────────────────────
        if progress_callback:
            progress_callback(f"[{stem}] Cutting dead space...")

        ok = cut_and_concat(input_path, keep_segments, cut_path, progress_callback)
        if not ok:
            if progress_callback:
                progress_callback(f"[{stem}] ✗ Cut failed")
            return None, None

        # ── Retime everything to new timeline ────────────────────────────────
        retimed_hype  = retime_timestamps(hype_timestamps, keep_segments)
        retimed_words = retime_words(words, keep_segments)

        # ── Step 2: Zoom ─────────────────────────────────────────────────────
        if progress_callback:
            progress_callback(f"[{stem}] Applying zoom effects ({len(retimed_hype)} triggers)...")

        _, _, _, new_duration = get_video_info(cut_path)
        zoom_events = build_zoom_events(retimed_hype, new_duration)
        apply_zooms_ffmpeg(cut_path, zoomed_path, zoom_events, progress_callback)

        # If zoom failed/was skipped, fall back to cut version
        if not os.path.exists(zoomed_path):
            shutil.copy2(cut_path, zoomed_path)

        # ── Step 3: Clean output ─────────────────────────────────────────────
        if progress_callback:
            progress_callback(f"[{stem}] Saving clean version...")
        shutil.copy2(zoomed_path, clean_out)

        # ── Step 4: Captions ─────────────────────────────────────────────────
        if progress_callback:
            progress_callback(f"[{stem}] Burning captions ({len(retimed_words)} words)...")

        style = CaptionStyle(font_size=68, position_y_ratio=0.78)
        burn_captions(zoomed_path, captions_out, retimed_words, style, progress_callback)

        if progress_callback:
            progress_callback(f"[{stem}] ✓ Done")

        return clean_out, captions_out

    except Exception as e:
        if progress_callback:
            progress_callback(f"[{stem}] ✗ Error: {e}")
        import traceback
        print(traceback.format_exc())
        return None, None

    finally:
        # Cleanup temp files
        for f in [cut_path, zoomed_path]:
            try:
                if os.path.exists(f):
                    os.remove(f)
            except Exception:
                pass
        try:
            os.rmdir(tmp_dir)
        except Exception:
            pass
