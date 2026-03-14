"""
transcribe.py — Whisper transcription with custom keyword detection.
Zoom triggers come from VOLUME SPIKES (shouting detection) via FFmpeg,
not from word matching — much more reliable for FPS reactions.
Custom phrases like "hell naaaahh", "OH MY GOD" use fuzzy matching.
"""

import whisper
import torch
import subprocess
import json
import re
import os
import tempfile
import numpy as np
from dataclasses import dataclass
from typing import List, Optional


# ── Data Types ────────────────────────────────────────────────────────────────

@dataclass
class Word:
    text: str
    start: float
    end: float
    confidence: float = 1.0

    @property
    def clean(self) -> str:
        return self.text.strip().lower().strip(".,!?;:'\"")


# ── Custom Keywords ────────────────────────────────────────────────────────────
# Edit this list freely — add your own catchphrases.
# Stretched vowels work: "naaaahh" will match "nah", "hell naahh" matches "hell nah"
# Multi-word phrases supported: "oh my god" matches across 3 consecutive words

CUSTOM_PHRASES = [
    # Your personal catchphrases
    "hell nah",
    "hell no",
    "hell yeah",
    "oh my god",
    "oh my",
    "oh no",
    "no way",
    "no no no",
    "let's go",
    "lets go",
    "bro what",
    "what the",
    "are you serious",
    "are you kidding",
    "i'm dead",
    "im dead",
    "actually",
    "insane",
    "unreal",
    "ridiculous",
    "yes yes",
    "get out",
    "get rekt",
    "easy",
    "clutch",
    "ace",
    "one tap",
    "headshot",
    "hold on",
    "wait wait",
    "what",
    "bro",
    "yo",
    "yoo",
]


def normalize_stretched(text: str) -> str:
    """
    Collapse stretched vowels so Whisper transcriptions match your list.
    'naaaahh' → 'nah', 'yooooo' → 'yo', 'goooood' → 'god'
    """
    text = text.lower().strip()
    # Collapse 3+ repeated chars to 1
    text = re.sub(r'(.)\1{2,}', r'\1', text)
    # Collapse 2 repeated at end (nahh → nah)
    text = re.sub(r'(.)\1$', r'\1', text)
    return text


def words_match_phrase(word_window: List[str], phrase: str) -> bool:
    phrase_words = phrase.lower().split()
    if len(word_window) != len(phrase_words):
        return False
    for w, p in zip(word_window, phrase_words):
        if normalize_stretched(w) != normalize_stretched(p):
            return False
    return True


def find_phrase_timestamps(words: List[Word]) -> List[float]:
    """
    Scan transcript for custom phrases, return start timestamps.
    Fuzzy-matches stretched vowels.
    """
    hits = []
    n = len(words)

    for i in range(n):
        for phrase in CUSTOM_PHRASES:
            phrase_len = len(phrase.split())
            if i + phrase_len > n:
                continue
            window = [words[i + j].clean for j in range(phrase_len)]
            if words_match_phrase(window, phrase):
                hits.append(words[i].start)
                break

    return hits


# ── Volume Spike Detection ─────────────────────────────────────────────────────

def detect_volume_spikes(
    video_path: str,
    spike_threshold_db: float = -20.0,
    min_gap: float = 2.5,
    progress_callback=None,
) -> List[float]:
    """
    Detect moments where your voice suddenly gets louder (shouting = zoom trigger).
    Uses FFmpeg ebur128 loudness meter for accurate per-moment volume.
    """
    if progress_callback:
        progress_callback("Detecting shout moments (volume spikes)...")

    cmd = [
        "ffmpeg", "-i", video_path,
        "-af", "ebur128=peak=true",
        "-f", "null", "-"
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)

    timestamps = []
    loudness_values = []

    for line in result.stderr.split('\n'):
        m = re.search(r't:\s*([\d.]+)\s+M:\s*([-\d.inf]+)', line)
        if m:
            try:
                t = float(m.group(1))
                loud = float(m.group(2))
                timestamps.append(t)
                loudness_values.append(loud)
            except ValueError:
                continue

    if len(timestamps) < 5:
        if progress_callback:
            progress_callback("Using fallback spike detection...")
        return _detect_spikes_fallback(video_path, spike_threshold_db, min_gap)

    values = np.array(loudness_values)
    times = np.array(timestamps)

    # Replace non-finite with low value
    values = np.where(np.isfinite(values), values, -70.0)

    # Rolling median baseline (2-second window)
    dt = float(times[1] - times[0]) if len(times) > 1 else 0.1
    window = max(1, int(2.0 / dt))
    baseline = np.array([
        np.median(values[max(0, i - window): i + window])
        for i in range(len(values))
    ])

    # Spike = loud AND significantly above local baseline
    spike_mask = (values > spike_threshold_db) & (values > baseline + 8.0)
    spike_indices = np.where(spike_mask)[0]

    spikes = []
    last_spike = -min_gap

    for idx in spike_indices:
        t = float(times[idx])
        if t - last_spike >= min_gap:
            spikes.append(t)
            last_spike = t

    if progress_callback:
        progress_callback(f"Found {len(spikes)} shout moments")

    return spikes


def _detect_spikes_fallback(
    video_path: str,
    threshold_db: float = -20.0,
    min_gap: float = 2.5,
) -> List[float]:
    """Fallback: find end-of-silence moments as rough spike proxy."""
    cmd = [
        "ffmpeg", "-i", video_path,
        "-af", f"silencedetect=noise={threshold_db}dB:d=0.15",
        "-f", "null", "-"
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    ends = re.findall(r"silence_end: ([\d.]+)", result.stderr)

    spikes = []
    last = -min_gap
    for e in ends:
        t = float(e)
        if t - last >= min_gap:
            spikes.append(t)
            last = t
    return spikes


# ── Whisper ────────────────────────────────────────────────────────────────────

def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(model_size: str = "large-v3") -> whisper.Whisper:
    device = get_device()
    print(f"Loading Whisper '{model_size}' on {device.upper()}...")
    return whisper.load_model(model_size, device=device)



def extract_voice_audio(video_path: str, progress_callback=None) -> str:
    """
    Extract and enhance voice frequencies from mixed game+mic audio.
    
    The problem: game audio (gunshots, music, footsteps) drowns out your voice.
    Whisper hears the whole mix and gets confused, producing garbage like "sticksie".
    
    The fix:
      1. Bandpass filter 150Hz-3400Hz  — isolates human voice frequencies
      2. Dynamic normalization          — brings quiet voice up to Whisper-readable level
      3. Noise gate                     — silences parts with no voice activity
    
    Returns path to a temp WAV file. Caller must delete it after use.
    """
    if progress_callback:
        progress_callback("Extracting voice from audio...")

    tmp = tempfile.NamedTemporaryFile(suffix="_voice.wav", delete=False)
    tmp.close()
    out_path = tmp.name

    # Audio filter chain:
    # highpass=150Hz    — removes bass rumble, gunshots, explosions
    # lowpass=3400Hz    — removes high-freq game sounds, keeps voice clarity
    # dynaudnorm        — normalises volume dynamically so quiet speech is audible
    # afftdn            — FFT-based noise reduction (reduces constant game bg noise)
    af = (
        "highpass=f=150,"
        "lowpass=f=3400,"
        "dynaudnorm=f=150:g=15:p=0.95,"
        "afftdn=nf=-20"
    )

    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-vn",             # no video
        "-af", af,
        "-ar", "16000",    # Whisper's native sample rate
        "-ac", "1",        # mono — Whisper prefers mono
        "-f", "wav",
        out_path
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        # Fallback: just extract audio as-is without enhancement
        if progress_callback:
            progress_callback("Voice filter failed, using raw audio...")
        cmd_fallback = [
            "ffmpeg", "-y", "-i", video_path,
            "-vn", "-ar", "16000", "-ac", "1", "-f", "wav", out_path
        ]
        subprocess.run(cmd_fallback, capture_output=True)

    return out_path


def transcribe_audio(
    video_path: str,
    model: Optional[whisper.Whisper] = None,
    model_size: str = "base",
    language: str = "en",
    progress_callback=None,
) -> List[Word]:
    """
    Transcribe video audio → word-level timestamps.
    
    Automatically extracts and enhances voice frequencies before passing
    to Whisper — this fixes the core problem where game audio (gunshots,
    music, footsteps) causes Whisper to hallucinate garbage words.
    """
    if model is None:
        model = load_model(model_size)

    # Step 1: Extract voice-only audio (removes game sounds for Whisper)
    voice_path = extract_voice_audio(video_path, progress_callback)

    if progress_callback:
        progress_callback("Transcribing speech with Whisper...")

    try:
        result = model.transcribe(
            voice_path,            # Feed cleaned audio, not raw video
            language=language,
            word_timestamps=True,
            verbose=False,
            fp16=(get_device() == "cuda"),
            condition_on_previous_text=False,
            compression_ratio_threshold=2.0,
            logprob_threshold=-0.8,
            no_speech_threshold=0.7,
            temperature=0.0,
            best_of=1,
        )
    finally:
        # Always clean up temp voice file
        try:
            os.remove(voice_path)
        except Exception:
            pass

    words = []
    for segment in result.get("segments", []):
        for word_data in segment.get("words", []):
            words.append(Word(
                text=word_data["word"],
                start=word_data["start"],
                end=word_data["end"],
                confidence=word_data.get("probability", 1.0),
            ))

    if progress_callback:
        progress_callback(f"Transcribed {len(words)} words")

    return words


def get_hype_moments(
    words: List[Word],
    video_path: str,
    progress_callback=None,
) -> List[float]:
    """
    Combine volume spike detection + custom phrase matching.
    Returns merged, deduplicated list of hype timestamps for zoom triggers.
    """
    volume_spikes = detect_volume_spikes(video_path, progress_callback=progress_callback)
    phrase_hits = find_phrase_timestamps(words)

    if progress_callback and phrase_hits:
        progress_callback(f"Phrase matches: {len(phrase_hits)} | Volume spikes: {len(volume_spikes)}")

    # Merge and deduplicate (keep one trigger per 2s window)
    all_moments = sorted(volume_spikes + phrase_hits)
    merged = []
    last = -3.0

    for t in all_moments:
        if t - last >= 2.0:
            merged.append(t)
            last = t

    return merged


def build_caption_groups(
    words: List[Word],
    max_words: int = 3,
    max_duration: float = 2.0,
) -> List[List[Word]]:
    """Group words into TikTok-style caption chunks (2-3 words)."""
    if not words:
        return []

    groups = []
    current_group = []

    for word in words:
        if not current_group:
            current_group.append(word)
            continue
        group_duration = word.end - current_group[0].start
        if len(current_group) >= max_words or group_duration > max_duration:
            groups.append(current_group)
            current_group = [word]
        else:
            current_group.append(word)

    if current_group:
        groups.append(current_group)

    return groups
