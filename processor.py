"""
processor.py — Single-clip pipeline orchestration.
No bulk threading — processes one clip at a time to avoid audio sync issues.
"""

import os
import threading
import whisper
from typing import List, Callable, Optional
from pathlib import Path

from pipeline.silence import find_keep_segments
from pipeline.transcribe import transcribe_audio, get_hype_moments, load_model
from pipeline.render import process_clip

SUPPORTED_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


def is_video_file(path: str) -> bool:
    return Path(path).suffix.lower() in SUPPORTED_EXTENSIONS


def scan_input(paths: List[str]) -> List[str]:
    """Expand folders and filter to video files only."""
    videos = []
    for p in paths:
        if os.path.isdir(p):
            for f in sorted(os.listdir(p)):
                full = os.path.join(p, f)
                if is_video_file(full):
                    videos.append(full)
        elif is_video_file(p):
            videos.append(p)
    return videos


def process_single_clip(
    video_path: str,
    output_dir: str,
    whisper_model: whisper.Whisper,
    silence_threshold: float = -35.0,
    motion_threshold: float = 8.0,
    log: Callable[[str], None] = print,
    caption_confidence: float = 0.65,
) -> tuple:
    """
    Run full pipeline on one clip. Sequential, no threading.
    Returns (clean_path, captions_path) or (None, None) on failure.
    """
    name = Path(video_path).name
    log(f"━━ {name} ━━")

    try:
        # Step 1: Find interesting segments
        keep_segments = find_keep_segments(
            video_path,
            silence_threshold=silence_threshold,
            motion_threshold=motion_threshold,
            progress_callback=log,
        )

        total_kept = sum(s.duration for s in keep_segments)
        log(f"  ✓ Keeping {len(keep_segments)} segments ({total_kept:.1f}s)")

        if not keep_segments:
            log("  ✗ No interesting content found, skipping.")
            return None, None

        # Step 2: Transcribe (on original file — before any cuts)
        words = transcribe_audio(
            video_path,
            model=whisper_model,
            progress_callback=log,
        )
        log(f"  ✓ Transcribed {len(words)} words")

        # Step 3: Get hype moments (volume spikes + phrase matches)
        # Also runs on original file timestamps
        hype_timestamps = get_hype_moments(
            words=words,
            video_path=video_path,
            progress_callback=log,
        )
        log(f"  ✓ {len(hype_timestamps)} zoom triggers detected")

        # Step 4: Full render (cut → zoom → clean + captions)
        clean_path, captions_path = process_clip(
            input_path=video_path,
            output_dir=output_dir,
            keep_segments=keep_segments,
            words=words,
            hype_timestamps=hype_timestamps,
            progress_callback=log,
            caption_confidence=caption_confidence,
        )

        if clean_path and captions_path:
            log(f"  ✓ {Path(clean_path).name}")
            log(f"  ✓ {Path(captions_path).name}")
        else:
            log(f"  ✗ Render failed for {name}")

        return clean_path, captions_path

    except Exception as e:
        log(f"  ✗ Error: {e}")
        import traceback
        log(traceback.format_exc())
        return None, None


def run_queue(
    video_paths: List[str],
    output_dir: str,
    whisper_model_size: str = "base",
    silence_threshold: float = -35.0,
    motion_threshold: float = 8.0,
    log: Callable[[str], None] = print,
    on_clip_done: Optional[Callable[[int, int, str, str], None]] = None,
    on_complete: Optional[Callable[[List[tuple]], None]] = None,
    stop_event: Optional[threading.Event] = None,
    caption_confidence: float = 0.65,
):
    """
    Process a list of clips one by one (sequential, no threads).
    Safe to call from a background thread — just don't spawn sub-threads.
    """
    os.makedirs(output_dir, exist_ok=True)

    log(f"Loading Whisper '{whisper_model_size}'...")
    model = load_model(whisper_model_size)
    log("✓ Whisper ready\n")

    results = []
    total = len(video_paths)

    for i, video_path in enumerate(video_paths):
        if stop_event and stop_event.is_set():
            log("⚠ Processing stopped.")
            break

        log(f"\n[{i+1}/{total}] {Path(video_path).name}")

        clean, caps = process_single_clip(
            video_path=video_path,
            output_dir=output_dir,
            whisper_model=model,
            silence_threshold=silence_threshold,
            motion_threshold=motion_threshold,
            log=log,
            caption_confidence=caption_confidence,
        )
        results.append((clean, caps))

        if on_clip_done:
            on_clip_done(i + 1, total, clean or "", caps or "")

    done = sum(1 for r in results if r[0])
    log(f"\n✅ Finished. {done}/{total} clips processed successfully.")

    if on_complete:
        on_complete(results)

    return results
