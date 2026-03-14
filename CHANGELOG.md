# Changelog — AutoClips

All notable changes to this project are documented here.

---

## [v0.7] — Proxy Preview + Locked Loading Screen
### Fixed
- Caption editor was running at 0-1 FPS during scrubbing — root cause was
  H.264 inter-frame decoding requiring FFmpeg to seek back to a keyframe
  (up to 5 seconds back) on every scrub event
### Changed
- Editor now generates a **MJPEG proxy** on open before anything else:
  360p, every frame is a keyframe, so random-access seeking is instant
  regardless of position in the clip — same technique used by Premiere/DaVinci
- Full locking overlay shown during proxy generation with progress message
- Full locking overlay shown during Whisper transcription with
  "Please stand by" message — user cannot interact until Whisper finishes,
  preventing resource competition and partial results
- Playback loop runs at 15fps (smooth enough for editing, not CPU-heavy)
- Scrub events throttled to one frame extraction per 80ms to prevent queue buildup
- Frame cache increased to 120 frames with LRU eviction
- Background prefetch loads nearby frames while you edit
- Proxy file auto-deleted when editor window is closed
- Export always uses original full-quality video, never the proxy

---

## [v6] — Caption Editor
### Added
- Brand new manual caption editor opens as a separate window per clip
- Live video preview with frame scrubbing and play/pause
- Draggable timeline — move caption blocks left/right to shift timing
- Resize handles on each caption block to trim start/end
- Whisper pre-fill on open — uncertain words shown in orange with [?] marker
- Double-click any caption (list or timeline) to edit text inline
- Add captions manually at playhead position or by double-clicking empty timeline
- Captions auto-saved as `.captions.json` next to the video — reopens without re-running Whisper
- Export directly from the editor to a captioned MP4
- Mouse wheel zoom on timeline

---

## [v5] — Voice Isolation + Confidence Toggle
### Fixed
- Core transcription issue: game audio (gunshots, footsteps, music) was drowning out mic
  and causing Whisper to hallucinate garbage words like "sticksie"
- Audio now pre-processed before Whisper: bandpass filter (150Hz–3400Hz) isolates
  voice frequencies, dynamic normalization brings quiet speech up, FFT noise reduction
  removes constant background game audio
### Added
- Confidence filter toggle checkbox — uncheck to show all words with zero filtering
- Confidence slider now has live color-coded hint as you drag:
  - Orange (30–60%): shows guesses
  - Green (75–80%): recommended for Darija + English mix
  - Red (89–95%): very strict, few captions shown

---

## [v4] — Better Model + Confidence Slider Fix
### Changed
- Default Whisper model changed from `base` to `large-v3` — significantly better
  accuracy on mixed Darija/English/French speech
- Default confidence threshold raised from 65% to 75%
### Fixed
- Duplicate confidence slider bug (appeared twice in settings panel)
### Added
- `large-v3` highlighted in the model dropdown as the recommended choice

---

## [v3] — Caption Overhaul + Darija Handling
### Fixed
- Ghost caption line removed — the white full-phrase preview that showed before
  you said anything is completely gone
- Whisper hallucinations reduced via stricter settings:
  `condition_on_previous_text=False`, tighter `logprob_threshold` and
  `compression_ratio_threshold`
- Per-word confidence filter (default 65%) silently skips uncertain words
  instead of showing garbage
### Changed
- Caption style: one word at a time, uppercase, yellow (#FFE600), heavy black
  outline — proper TikTok style
- Font auto-detection: uses Impact on Windows, Arial Black as fallback,
  bundled Poppins-Bold as last resort
- Stretched vowel normalization: "naaaahh" matches "nah" in keyword list
### Added
- Caption Confidence % slider in settings
- `fonts/Poppins-Bold.ttf` bundled with the app

---

## [v2] — Audio Sync Fix + Volume-Based Zoom
### Fixed
- Audio/video sync bug caused by `select` filter resetting PTS separately for
  audio and video tracks — switched to `trim`/`atrim` with identical timestamps
  per segment then `concat`, guaranteeing sync
- Removed bulk/threading processing that was causing audio from one clip to
  bleed into another
### Changed
- Clips now processed one at a time (sequential, not parallel)
- Zoom triggers now based on **volume spikes** (you shouting) detected via
  FFmpeg `ebur128` loudness meter, not word matching — much more reliable
### Added
- Custom keyword phrase editor in the GUI (one phrase per line)
- Fuzzy matching for stretched vowels: "hell naaaahh" matches "hell nah"
- Keyword list pre-populated with common FPS reaction phrases

---

## [v1] — Initial Release
### Added
- Automatic dead-space removal using FFmpeg silence detection + OpenCV motion
  analysis combined (only cuts when both audio AND video are inactive)
- Whisper speech transcription with word-level timestamps (GPU accelerated)
- Auto zoom effects on hype moments using FFmpeg zoompan filter
- Two output files per clip: `_clean.mp4` (no captions) and `_captions.mp4`
- Bulk processing queue (multiple clips)
- Dark gaming-aesthetic GUI with drag & drop file queue
- Settings: Whisper model selector, silence threshold slider, motion threshold slider
- Support for MP4, MOV, MKV, AVI, WEBM input formats
