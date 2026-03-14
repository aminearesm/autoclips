"""
silence.py — Detects and removes boring/silent segments from gameplay clips.
Uses FFmpeg silence detection + OpenCV motion analysis combined.
Tuned for FPS games (high motion threshold).
"""

import subprocess
import json
import re
import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class Segment:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def get_video_duration(video_path: str) -> float:
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", video_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    data = json.loads(result.stdout)
    return float(data["format"]["duration"])


def detect_silent_segments(
    video_path: str,
    silence_threshold: float = -35.0,  # dB
    min_silence_duration: float = 1.2,  # seconds
) -> List[Segment]:
    """Use FFmpeg to find silent audio segments."""
    cmd = [
        "ffmpeg", "-i", video_path,
        "-af", f"silencedetect=noise={silence_threshold}dB:d={min_silence_duration}",
        "-f", "null", "-"
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    output = result.stderr

    silences = []
    starts = re.findall(r"silence_start: ([\d.]+)", output)
    ends = re.findall(r"silence_end: ([\d.]+)", output)

    for s, e in zip(starts, ends):
        silences.append(Segment(float(s), float(e)))

    return silences


def detect_low_motion_segments(
    video_path: str,
    motion_threshold: float = 8.0,   # lower = more sensitive (FPS tuned)
    min_boring_duration: float = 1.5, # seconds of low motion to qualify
    sample_fps: float = 4.0,          # frames per second to sample
) -> List[Segment]:
    """Use OpenCV to detect segments with little visual activity."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = max(1, int(fps / sample_fps))

    boring_segments = []
    boring_start = None
    last_time = 0.0

    prev_gray = None
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval != 0:
            frame_idx += 1
            continue

        current_time = frame_idx / fps
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        if prev_gray is not None:
            diff = cv2.absdiff(prev_gray, gray)
            motion_score = np.mean(diff)

            if motion_score < motion_threshold:
                if boring_start is None:
                    boring_start = current_time
            else:
                if boring_start is not None:
                    duration = current_time - boring_start
                    if duration >= min_boring_duration:
                        boring_segments.append(Segment(boring_start, current_time))
                    boring_start = None

        prev_gray = gray
        last_time = current_time
        frame_idx += 1

    # Close any open boring segment at end
    if boring_start is not None:
        duration = last_time - boring_start
        if duration >= min_boring_duration:
            boring_segments.append(Segment(boring_start, last_time))

    cap.release()
    return boring_segments


def merge_segments(segments: List[Segment], gap_tolerance: float = 0.3) -> List[Segment]:
    """Merge overlapping or very close segments."""
    if not segments:
        return []

    sorted_segs = sorted(segments, key=lambda s: s.start)
    merged = [sorted_segs[0]]

    for seg in sorted_segs[1:]:
        last = merged[-1]
        if seg.start <= last.end + gap_tolerance:
            merged[-1] = Segment(last.start, max(last.end, seg.end))
        else:
            merged.append(seg)

    return merged


def compute_keep_segments(
    video_duration: float,
    cut_segments: List[Segment],
    min_keep_duration: float = 0.5,
) -> List[Segment]:
    """Invert cut segments to get segments we KEEP."""
    if not cut_segments:
        return [Segment(0.0, video_duration)]

    keep = []
    cursor = 0.0

    for cut in sorted(cut_segments, key=lambda s: s.start):
        if cut.start > cursor + min_keep_duration:
            keep.append(Segment(cursor, cut.start))
        cursor = max(cursor, cut.end)

    if cursor < video_duration - min_keep_duration:
        keep.append(Segment(cursor, video_duration))

    return keep


def find_keep_segments(
    video_path: str,
    silence_threshold: float = -35.0,
    min_silence_duration: float = 1.2,
    motion_threshold: float = 8.0,
    min_boring_duration: float = 1.5,
    progress_callback=None,
) -> List[Segment]:
    """
    Main entry point. Returns list of keep segments after removing
    boring/silent parts. Both silence AND low-motion must overlap to cut.
    """
    if progress_callback:
        progress_callback("Detecting silent segments...")

    duration = get_video_duration(video_path)
    silent = detect_silent_segments(video_path, silence_threshold, min_silence_duration)

    if progress_callback:
        progress_callback("Analyzing motion...")

    boring = detect_low_motion_segments(video_path, motion_threshold, min_boring_duration)

    # Intersect: only cut where BOTH silence AND low motion overlap
    cut_segments = []
    for s in silent:
        for b in boring:
            overlap_start = max(s.start, b.start)
            overlap_end = min(s.end, b.end)
            if overlap_end - overlap_start > 0.8:
                cut_segments.append(Segment(overlap_start, overlap_end))

    # Also cut very long pure silences (>3s) even without motion check
    for s in silent:
        if s.duration > 3.0:
            cut_segments.append(s)

    merged_cuts = merge_segments(cut_segments)
    keep = compute_keep_segments(duration, merged_cuts)

    if progress_callback:
        progress_callback(f"Found {len(keep)} interesting segments (cut {len(merged_cuts)} boring parts)")

    return keep
