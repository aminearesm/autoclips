"""
zoom.py — Applies smooth punch-in zoom effects to video clips.
Triggers on hype words and high-motion moments. FPS-tuned.
Uses FFmpeg zoompan filter for smooth GPU-friendly rendering.
"""

import subprocess
import os
import json
import re
from dataclasses import dataclass
from typing import List, Tuple, Optional


@dataclass
class ZoomEvent:
    timestamp: float       # When to trigger zoom
    peak_scale: float      # Max zoom level (1.0 = no zoom, 1.15 = 15% in)
    duration: float        # Total zoom in+out duration in seconds
    center_x: float = 0.5  # Horizontal center (0-1)
    center_y: float = 0.5  # Vertical center (0-1)


def get_video_info(video_path: str) -> Tuple[int, int, float, float]:
    """Returns (width, height, fps, duration)."""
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
                fps = float(n) / float(d)
            break

    return width, height, fps, duration


def build_zoom_events(
    hype_timestamps: List[float],
    video_duration: float,
    peak_scale: float = 1.12,
    zoom_duration: float = 1.8,
    cooldown: float = 3.0,   # Min seconds between zooms
) -> List[ZoomEvent]:
    """
    Build a list of zoom events from hype word timestamps.
    Enforces cooldown to avoid zoom overload.
    """
    events = []
    last_zoom_end = -cooldown

    for ts in sorted(hype_timestamps):
        # Skip if too close to last zoom
        if ts < last_zoom_end + cooldown:
            continue
        # Skip if too close to video end
        if ts + zoom_duration > video_duration:
            continue

        events.append(ZoomEvent(
            timestamp=ts,
            peak_scale=peak_scale,
            duration=zoom_duration,
        ))
        last_zoom_end = ts + zoom_duration

    return events


def generate_zoompan_filter(
    zoom_events: List[ZoomEvent],
    width: int,
    height: int,
    fps: float,
    video_duration: float,
) -> str:
    """
    Generates FFmpeg zoompan filter expression for smooth zoom in/out.
    Uses easing for cinematic feel.
    """
    if not zoom_events:
        return None

    # Build a zoom expression that smoothly transitions
    # zoompan uses frame number, so convert timestamps to frame numbers
    zoom_parts = []
    x_parts = []
    y_parts = []

    total_frames = int(video_duration * fps)

    # Default: no zoom
    zoom_expr = "1"
    x_expr = "iw/2-(iw/zoom/2)"
    y_expr = "ih/2-(ih/zoom/2)"

    # For each zoom event, build conditional expressions
    # We'll use a series of if() conditions
    conditions = []

    for event in zoom_events:
        start_frame = int(event.timestamp * fps)
        total_event_frames = int(event.duration * fps)
        peak_frame = start_frame + total_event_frames // 2
        end_frame = start_frame + total_event_frames

        peak = event.peak_scale

        # Zoom in: linear ramp from 1.0 to peak_scale
        # Zoom out: linear ramp from peak_scale back to 1.0
        ramp_in = total_event_frames // 2
        ramp_out = total_event_frames - ramp_in

        # FFmpeg zoompan expression (frame number = 'n')
        cond = (
            f"if(between(n,{start_frame},{end_frame}),"
            f"if(lte(n,{peak_frame}),"
            f"1+({peak-1})*((n-{start_frame})/{ramp_in}),"
            f"1+({peak-1})*(1-((n-{peak_frame})/{ramp_out}))"
            f"),0)"
        )
        conditions.append(cond)

    if not conditions:
        return None

    # Combine all conditions (take max zoom at any point)
    combined = "+".join(conditions)
    zoom_final = f"max(1,{combined})"

    return zoom_final


def apply_zooms_ffmpeg(
    input_path: str,
    output_path: str,
    zoom_events: List[ZoomEvent],
    progress_callback=None,
) -> bool:
    """
    Apply zoom effects using FFmpeg. More efficient than MoviePy for this.
    Uses scale2ref + overlay approach for better performance.
    """
    if not zoom_events:
        # No zooms needed, just copy
        cmd = ["ffmpeg", "-y", "-i", input_path, "-c", "copy", output_path]
        subprocess.run(cmd, capture_output=True)
        return True

    width, height, fps, duration = get_video_info(input_path)

    zoom_expr = generate_zoompan_filter(zoom_events, width, height, fps, duration)

    if not zoom_expr:
        cmd = ["ffmpeg", "-y", "-i", input_path, "-c", "copy", output_path]
        subprocess.run(cmd, capture_output=True)
        return True

    if progress_callback:
        progress_callback(f"Applying {len(zoom_events)} zoom effects...")

    # zoompan filter: zoom=expr:x=expr:y=expr:d=1:fps=fps
    # d=1 means output one frame per input frame
    filter_complex = (
        f"[0:v]zoompan="
        f"z='{zoom_expr}':"
        f"x='iw/2-(iw/zoom/2)':"
        f"y='ih/2-(ih/zoom/2)':"
        f"d=1:"
        f"s={width}x{height}:"
        f"fps={fps}[v_zoomed]"
    )

    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-filter_complex", filter_complex,
        "-map", "[v_zoomed]",
        "-map", "0:a",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "18",
        "-c:a", "copy",
        output_path
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"Zoom warning: {result.stderr[-500:]}")
        # Fallback: copy without zoom
        cmd_fallback = ["ffmpeg", "-y", "-i", input_path, "-c", "copy", output_path]
        subprocess.run(cmd_fallback, capture_output=True)

    return True
