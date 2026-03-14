"""
caption_editor.py — Manual caption editor  (v0.7)

Performance architecture:
  1. On open → generate a PROXY video (360p, MJPEG, every frame is a keyframe)
     MJPEG = instant random-access seeking, no inter-frame decoding lag
  2. While proxy generates → loading overlay shown, UI fully locked
  3. After proxy → run Whisper (UI still locked, "please stand by" screen)
  4. After Whisper → UI unlocks, user edits with smooth proxy playback
  5. Export always uses the ORIGINAL full-quality video

Why MJPEG proxy:
  H.264/H.265 uses inter-frame compression. To seek to frame N, FFmpeg must
  decode from the previous keyframe (can be 2-5 seconds back). That's why
  scrubbing gives 0-1 FPS. MJPEG stores every frame independently — seeking
  is instant regardless of position.
"""

import tkinter as tk
from tkinter import ttk, messagebox, simpledialog, filedialog
import subprocess
import json
import os
import threading
import time
import shutil
import tempfile
from pathlib import Path
from PIL import Image, ImageTk, ImageDraw, ImageFont
import io

# Audio playback using sounddevice + soundfile (supports Python 3.14)
# Install: pip install sounddevice soundfile
try:
    import sounddevice as sd
    import soundfile as sf
    import numpy as np
    AUDIO_OK = True
except Exception:
    AUDIO_OK = False
    sd = None
    sf = None

# ── Colours ───────────────────────────────────────────────────────────────────
BG_DARK     = "#0d0d0f"
BG_PANEL    = "#141418"
BG_CARD     = "#1a1a20"
BG_INPUT    = "#111115"
ACCENT      = "#00e5ff"
ACCENT_DIM  = "#007a8a"
SUCCESS     = "#00ff7f"
WARNING     = "#ffaa00"
ERROR_RED   = "#ff4444"
TEXT_BRIGHT = "#f0f0f5"
TEXT_DIM    = "#6a6a7a"
BORDER      = "#2a2a35"
TIMELINE_BG = "#0a0a0e"
CAPTION_COL = "#FFE600"
CAPTION_LOW = "#ff8800"
PLAYHEAD    = "#ff3333"
OVERLAY_BG  = "#000000cc"

FONT_HEAD    = ("Consolas", 11, "bold")
FONT_LARGE   = ("Consolas", 14, "bold")
FONT_BODY    = ("Consolas", 10)
FONT_SMALL   = ("Consolas", 9)
FONT_MONO    = ("Consolas", 9)

# Proxy settings — balance between seek speed and visual quality
PROXY_WIDTH  = 480    # px width (height auto from aspect ratio)
PROXY_FPS    = 30     # match original — needed for accurate timestamps
PROXY_Q      = 5      # MJPEG quality 2–31, lower = better (5 is good)


# ── Caption Data Model ────────────────────────────────────────────────────────

class Caption:
    def __init__(self, text: str, start: float, end: float, confidence: float = 1.0):
        self.text       = text
        self.start      = start
        self.end        = end
        self.confidence = confidence  # 0.0=manual, <0.65=uncertain, >=0.65=confident

    @property
    def is_uncertain(self):
        return 0.0 < self.confidence < 0.65

    def to_dict(self):
        return {"text": self.text, "start": round(self.start, 3),
                "end": round(self.end, 3), "confidence": self.confidence}

    @classmethod
    def from_dict(cls, d):
        return cls(d["text"], d["start"], d["end"], d.get("confidence", 1.0))

    @classmethod
    def from_word(cls, word):
        return cls(word.text.strip(), word.start, word.end, word.confidence)


# ── Proxy Generator ───────────────────────────────────────────────────────────

def generate_proxy(
    video_path: str,
    proxy_path: str,
    progress_cb=None,
) -> bool:
    """
    Generate a low-res MJPEG proxy for smooth scrubbing.
    MJPEG = Motion JPEG — every frame is a full JPEG, so random seeking is
    instant (no need to decode back to a keyframe like H.264).

    Output: small .avi file stored in system temp dir.
    """
    if progress_cb:
        progress_cb("Generating preview proxy...")

    # Get original FPS and aspect ratio
    probe = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json",
         "-show_streams", video_path],
        capture_output=True, text=True
    )
    data = json.loads(probe.stdout)
    orig_w, orig_h = 1920, 1080
    fps_str = "30/1"
    for s in data.get("streams", []):
        if s.get("codec_type") == "video":
            orig_w = s.get("width", 1920)
            orig_h = s.get("height", 1080)
            fps_str = s.get("r_frame_rate", "30/1")
            break

    proxy_h = int(PROXY_WIDTH * orig_h / orig_w)
    # Make dimensions even (required by most codecs)
    proxy_h = proxy_h if proxy_h % 2 == 0 else proxy_h + 1

    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-vf", f"scale={PROXY_WIDTH}:{proxy_h}",
        "-c:v", "mjpeg",
        "-q:v", str(PROXY_Q),     # MJPEG quality
        "-r", fps_str,             # Keep original FPS for accurate timestamps
        "-an",                     # No audio in proxy (not needed for preview)
        proxy_path
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        if progress_cb:
            progress_cb(f"Proxy failed: {result.stderr[-200:]}")
        return False

    if progress_cb:
        size_mb = os.path.getsize(proxy_path) / 1_000_000
        progress_cb(f"Proxy ready ({size_mb:.1f} MB)")

    return True


# ── Frame Reader ──────────────────────────────────────────────────────────────

class ProxyFrameReader:
    """
    Fast frame reader using the MJPEG proxy.
    Since every frame is a keyframe, FFmpeg can seek instantly to any position.
    Frames are cached in memory (LRU, max 120 frames ≈ ~4s at 30fps).
    """

    MAX_CACHE = 120

    def __init__(self, proxy_path: str, orig_duration: float,
                 preview_w: int = PROXY_WIDTH):
        self.proxy_path   = proxy_path
        self.duration     = orig_duration
        self.preview_w    = preview_w
        self._cache       = {}          # ts_key → PIL.Image
        self._cache_order = []          # LRU order
        self._lock        = threading.Lock()
        self._prefetch_q  = []          # timestamps to prefetch
        self._prefetch_thread = None

    def get_frame(self, timestamp: float, width: int = None) -> Image.Image:
        """Return PIL Image for given timestamp. Uses cache, falls back to FFmpeg."""
        ts = round(max(0.0, min(timestamp, self.duration - 0.05)), 2)
        key = f"{ts:.2f}"

        with self._lock:
            if key in self._cache:
                # Move to end (most recently used)
                self._cache_order.remove(key)
                self._cache_order.append(key)
                return self._cache[key]

        img = self._extract(ts)

        with self._lock:
            if key not in self._cache:
                self._cache[key] = img
                self._cache_order.append(key)
                # Evict oldest if over limit
                while len(self._cache_order) > self.MAX_CACHE:
                    old = self._cache_order.pop(0)
                    self._cache.pop(old, None)

        return img

    def _extract(self, ts: float) -> Image.Image:
        """Extract one frame from proxy using FFmpeg."""
        cmd = [
            "ffmpeg",
            "-ss", f"{ts:.3f}",          # Seek BEFORE input = fast for MJPEG
            "-i", self.proxy_path,
            "-vframes", "1",
            "-f", "image2pipe",
            "-vcodec", "png",
            "-loglevel", "error",
            "-"
        ]
        r = subprocess.run(cmd, capture_output=True, timeout=5)
        if r.returncode != 0 or not r.stdout:
            return self._blank()
        try:
            return Image.open(io.BytesIO(r.stdout)).convert("RGB")
        except Exception:
            return self._blank()

    def _blank(self) -> Image.Image:
        h = int(self.preview_w * 9 / 16)
        return Image.new("RGB", (self.preview_w, h), (15, 15, 20))

    def prefetch(self, timestamps: list):
        """Background prefetch frames around current position."""
        def run():
            for ts in timestamps:
                self.get_frame(ts)
        if self._prefetch_thread and self._prefetch_thread.is_alive():
            return
        self._prefetch_thread = threading.Thread(target=run, daemon=True)
        self._prefetch_thread.start()

    def clear(self):
        with self._lock:
            self._cache.clear()
            self._cache_order.clear()


# ── Loading Overlay ───────────────────────────────────────────────────────────

class LoadingOverlay(tk.Frame):
    """
    Full-window blocking overlay shown during proxy generation and Whisper.
    User cannot interact with anything underneath while this is visible.
    """

    def __init__(self, parent):
        super().__init__(parent, bg="#000000")
        self.place(relx=0, rely=0, relwidth=1, relheight=1)
        self.lift()

        inner = tk.Frame(self, bg=BG_CARD,
            highlightbackground=ACCENT, highlightthickness=2)
        inner.place(relx=0.5, rely=0.5, anchor=tk.CENTER)

        self.icon_label = tk.Label(inner, text="⟳",
            font=("Consolas", 40, "bold"), bg=BG_CARD, fg=ACCENT)
        self.icon_label.pack(padx=50, pady=(30, 10))

        self.title_label = tk.Label(inner, text="PREPARING...",
            font=FONT_LARGE, bg=BG_CARD, fg=TEXT_BRIGHT)
        self.title_label.pack(pady=(0, 6))

        self.msg_label = tk.Label(inner, text="",
            font=FONT_SMALL, bg=BG_CARD, fg=TEXT_DIM,
            wraplength=340, justify=tk.CENTER)
        self.msg_label.pack(padx=40, pady=(0, 10))

        self.progress_bar = ttk.Progressbar(inner, mode="indeterminate",
            length=340)
        self.progress_bar.pack(padx=30, pady=(0, 30))
        self.progress_bar.start(12)

        self._spin_chars = ["⟳", "↻", "⟲", "↺"]
        self._spin_idx = 0
        self._spin()

    def set_text(self, title: str, msg: str = ""):
        self.title_label.config(text=title)
        self.msg_label.config(text=msg)

    def _spin(self):
        self._spin_idx = (self._spin_idx + 1) % len(self._spin_chars)
        try:
            self.icon_label.config(text=self._spin_chars[self._spin_idx])
            self.after(200, self._spin)
        except tk.TclError:
            pass


# ── Caption Editor Window ─────────────────────────────────────────────────────

class CaptionEditor(tk.Toplevel):
    TIMELINE_H    = 90
    TIMELINE_PAD  = 40
    CAPTION_ROW_H = 30
    PREVIEW_W     = PROXY_WIDTH
    MAX_PREVIEW_H = 260    # px — hard cap so buttons always stay visible

    def __init__(self, parent, video_path: str, whisper_model=None):
        super().__init__(parent)
        self.video_path    = video_path
        self.whisper_model = whisper_model
        self.captions      = []
        self.selected_idx  = -1
        self.playhead_t    = 0.0
        self.is_playing    = False
        self._frame_img    = None
        self._drag_state   = None
        self._tl_zoom      = 80.0
        self._tl_offset    = 0.0
        self.proxy_path    = None
        self.reader        = None
        self._last_scrub   = 0.0       # throttle scrub events

        stem = Path(video_path).stem
        self.title(f"Caption Editor — {stem}")
        self.geometry("1150x780")
        self.minsize(920, 660)
        self.configure(bg=BG_DARK)

        # Get duration from original video
        self.duration = self._probe_duration(video_path)

        # Audio state
        self._audio_path    = None   # extracted WAV for playback
        self._audio_data    = None   # loaded numpy array
        self._audio_sr      = 44100
        self._audio_playing = False
        self._audio_frame   = 0
        self._sd_stream     = None
        self._audio_offset = 0.0    # timestamp when playback started
        self._audio_start_wall = 0.0
        self._volume       = 0.8    # 0.0 – 1.0

        self._build_ui()

        # Start the two-stage init sequence after window draws
        self.after(100, self._start_init_sequence)

    # ── Init Sequence ─────────────────────────────────────────────────────────

    def _start_init_sequence(self):
        """
        Stage 1: Generate proxy
        Stage 2: Run Whisper (or load saved captions)
        Both stages show the loading overlay and lock the UI.
        """
        self.overlay = LoadingOverlay(self)
        self.overlay.set_text(
            "GENERATING PREVIEW",
            "Creating a fast-seek proxy for smooth playback.\nThis takes about 10–20 seconds."
        )
        threading.Thread(target=self._stage1_proxy, daemon=True).start()

    def _stage1_proxy(self):
        """Background: generate proxy video + extract audio for playback."""
        tmp_dir = Path(tempfile.gettempdir())
        stem = Path(self.video_path).stem
        proxy_path = str(tmp_dir / f"{stem}_proxy.avi")
        audio_path = str(tmp_dir / f"{stem}_preview.wav")

        # Generate video proxy
        ok = generate_proxy(
            self.video_path,
            proxy_path,
            progress_cb=lambda m: self.after(0, lambda: self.overlay.set_text(
                "GENERATING PREVIEW", m))
        )

        if ok and os.path.exists(proxy_path):
            self.proxy_path = proxy_path
            self.reader = ProxyFrameReader(proxy_path, self.duration, self.PREVIEW_W)
        else:
            self.reader = ProxyFrameReader(self.video_path, self.duration, self.PREVIEW_W)

        # Extract full original audio for playback (unmodified — user hears real mix)
        self.after(0, lambda: self.overlay.set_text(
            "GENERATING PREVIEW", "Extracting audio for preview..."))
        audio_ok = self._extract_preview_audio(audio_path)
        if audio_ok:
            self._audio_path = audio_path

        self.after(0, self._stage2_whisper)

    def _extract_preview_audio(self, out_path: str) -> bool:
        """
        Extract original unmodified audio as WAV for sounddevice playback.
        This is the FULL mix (voice + game) so the user can hear everything.
        Whisper gets the voice-isolated version separately — this is just for preview.
        """
        cmd = [
            "ffmpeg", "-y", "-i", self.video_path,
            "-vn",                     # no video
            "-acodec", "pcm_s16le",    # uncompressed WAV — sounddevice plays this reliably
            "-ar", "44100",
            "-ac", "2",                # stereo
            out_path
        ]
        r = subprocess.run(cmd, capture_output=True)
        return r.returncode == 0 and os.path.exists(out_path)

    def _stage2_whisper(self):
        """Check for saved captions or run Whisper."""
        json_path = Path(self.video_path).with_suffix(".captions.json")

        if json_path.exists():
            # Load saved — no need for Whisper
            try:
                data = json.loads(json_path.read_text(encoding="utf-8"))
                self.captions = [Caption.from_dict(d) for d in data]
            except Exception:
                self.captions = []
            self.after(0, self._finish_init)
            return

        # Run Whisper
        self.overlay.set_text(
            "WHISPER IS ANALYZING YOUR CLIP",
            "Please stand by — transcribing speech.\n"
            "This may take 1–3 minutes depending on clip length.\n\n"
            "Do not close this window."
        )
        threading.Thread(target=self._run_whisper, daemon=True).start()

    def _run_whisper(self):
        try:
            from pipeline.transcribe import transcribe_audio, load_model
            model = self.whisper_model or load_model("base")

            def update(msg):
                self.after(0, lambda: self.overlay.set_text(
                    "WHISPER IS ANALYZING YOUR CLIP", msg))

            words = transcribe_audio(
                self.video_path,
                model=model,
                progress_callback=update,
            )
            new_caps = [Caption.from_word(w) for w in words if w.text.strip()]
            self.captions = sorted(new_caps, key=lambda c: c.start)

            # Auto-save after Whisper
            self._save_captions_silent()

        except Exception as e:
            self.after(0, lambda: self.overlay.set_text(
                "WHISPER FAILED", str(e)))
            import time as t
            t.sleep(2)

        self.after(0, self._finish_init)

    def _finish_init(self):
        """Called after proxy + Whisper are both done. Unlocks the UI."""
        # Show first frame
        self._show_frame(0.0)

        # Refresh UI
        self._refresh_list()
        self._draw_timeline()

        uncertain = sum(1 for c in self.captions if c.is_uncertain)
        n = len(self.captions)

        # Remove overlay
        self.overlay.destroy()

        # Prefetch first few seconds
        if self.reader:
            self.reader.prefetch([i * 0.5 for i in range(20)])

        status = f"{n} captions loaded"
        if uncertain:
            status += f"  •  {uncertain} uncertain (orange) — double-click to fix"
        self._set_status(status)

    # ── UI Build ──────────────────────────────────────────────────────────────

    def _build_ui(self):
        # Top bar
        top = tk.Frame(self, bg=BG_PANEL, height=48)
        top.pack(fill=tk.X)
        top.pack_propagate(False)
        tk.Frame(top, bg=ACCENT, width=4).pack(side=tk.LEFT, fill=tk.Y)
        tk.Label(top, text="✏  CAPTION EDITOR",
            font=FONT_HEAD, bg=BG_PANEL, fg=ACCENT).pack(side=tk.LEFT, padx=14)
        self.status_label = tk.Label(top, text="Initializing...",
            font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_DIM)
        self.status_label.pack(side=tk.LEFT, padx=10)
        self._btn(top, "⬇ EXPORT", self._export, SUCCESS).pack(
            side=tk.RIGHT, padx=8, pady=7)
        self._btn(top, "💾 SAVE", self._save_captions, ACCENT).pack(
            side=tk.RIGHT, padx=4, pady=7)

        # Main area
        main = tk.Frame(self, bg=BG_DARK)
        main.pack(fill=tk.BOTH, expand=True)

        # Left: preview + transport
        left = tk.Frame(main, bg=BG_DARK, width=self.PREVIEW_W + 24)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(8, 4), pady=8)
        left.pack_propagate(False)
        self._build_preview(left)
        self._build_transport(left)

        # Right: caption list
        right = tk.Frame(main, bg=BG_CARD,
            highlightbackground=BORDER, highlightthickness=1)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(4, 8), pady=8)
        self._build_caption_list(right)

        # Bottom: timeline
        btm = tk.Frame(self, bg=BG_DARK)
        btm.pack(fill=tk.X, side=tk.BOTTOM, padx=8, pady=(0, 8))
        self._build_timeline(btm)

    def _build_preview(self, parent):
        """
        Build a resizable preview canvas.
        The canvas is fixed at PREVIEW_W x MAX_PREVIEW_H.
        Frames are letterboxed/pillarboxed to fit — never cropped.
        User can drag the divider (sash) on the paned window to resize.
        """
        dur_probe = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json",
             "-show_streams", self.video_path],
            capture_output=True, text=True)
        self._vid_w, self._vid_h = 16, 9
        try:
            for s in json.loads(dur_probe.stdout).get("streams", []):
                if s.get("codec_type") == "video":
                    self._vid_w = s["width"]
                    self._vid_h = s["height"]
                    break
        except Exception:
            pass

        # Canvas is always PREVIEW_W x MAX_PREVIEW_H
        # Images are scaled-to-fit (letterbox/pillarbox) inside it
        self.preview_canvas = tk.Canvas(parent,
            width=self.PREVIEW_W, height=self.MAX_PREVIEW_H,
            bg="#000000", highlightthickness=0)
        self.preview_canvas.pack(fill=tk.BOTH, expand=True)
        self.preview_canvas.bind("<Configure>", self._on_preview_resize)

        self.preview_canvas.create_text(
            self.PREVIEW_W // 2, self.MAX_PREVIEW_H // 2,
            text="Generating proxy...", fill=TEXT_DIM, font=FONT_SMALL,
            tags="placeholder")

    def _on_preview_resize(self, event):
        """Canvas was resized by user — redraw current frame to fit new size."""
        if self.reader and self.playhead_t >= 0:
            self._show_frame(self.playhead_t)

    def _build_transport(self, parent):
        frame = tk.Frame(parent, bg=BG_DARK)
        frame.pack(fill=tk.X, pady=(6, 0))

        # Scrub slider — throttled to avoid re-extracting on every tiny movement
        self.scrub_var = tk.DoubleVar(value=0.0)
        self.scrub = tk.Scale(frame, variable=self.scrub_var,
            from_=0.0, to=self.duration,
            orient=tk.HORIZONTAL, resolution=0.03,
            bg=BG_DARK, fg=TEXT_DIM, troughcolor=BG_INPUT,
            highlightthickness=0, sliderrelief="flat", bd=0, showvalue=False,
            command=self._on_scrub)
        self.scrub.pack(fill=tk.X, padx=4)

        self.time_label = tk.Label(frame, text="0:00.00 / 0:00.00",
            font=FONT_MONO, bg=BG_DARK, fg=ACCENT)
        self.time_label.pack()

        btn_row = tk.Frame(frame, bg=BG_DARK)
        btn_row.pack(pady=4)
        self._btn(btn_row, "◀◀", lambda: self._seek(-5), TEXT_DIM,
            padx=8, pady=4).pack(side=tk.LEFT, padx=2)
        self.play_btn = self._btn(btn_row, "▶", self._toggle_play,
            ACCENT, padx=12, pady=4)
        self.play_btn.pack(side=tk.LEFT, padx=2)
        self._btn(btn_row, "▶▶", lambda: self._seek(5), TEXT_DIM,
            padx=8, pady=4).pack(side=tk.LEFT, padx=2)

        # Volume slider
        vol_row = tk.Frame(frame, bg=BG_DARK)
        vol_row.pack(fill=tk.X, padx=4, pady=(2, 0))
        tk.Label(vol_row, text="🔊", font=FONT_SMALL,
            bg=BG_DARK, fg=TEXT_DIM).pack(side=tk.LEFT)
        self._vol_var = tk.DoubleVar(value=self._volume)
        tk.Scale(vol_row, variable=self._vol_var, from_=0.0, to=1.0,
            orient=tk.HORIZONTAL, resolution=0.05,
            bg=BG_DARK, fg=TEXT_DIM, troughcolor=BG_INPUT,
            highlightthickness=0, sliderrelief="flat", bd=0, showvalue=False,
            command=self._on_volume_change
        ).pack(fill=tk.X, expand=True, side=tk.LEFT)
        tk.Label(vol_row, text="🔇", font=FONT_SMALL,
            bg=BG_DARK, fg=TEXT_DIM).pack(side=tk.RIGHT)

        tk.Frame(frame, bg=BORDER, height=1).pack(fill=tk.X, padx=4, pady=6)
        self._btn(frame, "+ ADD CAPTION HERE", self._add_at_cursor,
            CAPTION_COL, font=FONT_SMALL).pack(fill=tk.X, padx=4, pady=2)

    def _build_caption_list(self, parent):
        tk.Label(parent, text="CAPTIONS", font=FONT_HEAD,
            bg=BG_CARD, fg=ACCENT).pack(anchor=tk.W, padx=10, pady=(8, 4))
        tk.Frame(parent, bg=BORDER, height=1).pack(fill=tk.X, padx=8, pady=(0, 4))

        lf = tk.Frame(parent, bg=BG_CARD)
        lf.pack(fill=tk.BOTH, expand=True, padx=4)
        scroll = tk.Scrollbar(lf, bg=BG_INPUT, troughcolor=BG_INPUT)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.cap_listbox = tk.Listbox(lf,
            bg=BG_INPUT, fg=TEXT_BRIGHT,
            selectbackground=ACCENT_DIM, selectforeground=TEXT_BRIGHT,
            font=FONT_MONO, borderwidth=0, highlightthickness=0,
            width=28, yscrollcommand=scroll.set)
        self.cap_listbox.pack(fill=tk.BOTH, expand=True)
        scroll.config(command=self.cap_listbox.yview)
        self.cap_listbox.bind("<Double-Button-1>", self._edit_selected)
        self.cap_listbox.bind("<<ListboxSelect>>", self._on_list_select)
        self.cap_listbox.bind("<Delete>", self._delete_selected)

        ctrl = tk.Frame(parent, bg=BG_CARD)
        ctrl.pack(fill=tk.X, padx=6, pady=6)
        self._btn(ctrl, "✏ EDIT", self._edit_selected,
            ACCENT, font=FONT_SMALL, pady=4).pack(side=tk.LEFT, padx=2)
        self._btn(ctrl, "🗑 DEL", self._delete_selected,
            ERROR_RED, font=FONT_SMALL, pady=4).pack(side=tk.LEFT, padx=2)
        self._btn(ctrl, "⟳ RE-RUN WHISPER", self._rerun_whisper,
            WARNING, font=FONT_SMALL, pady=4).pack(side=tk.RIGHT, padx=2)

    def _build_timeline(self, parent):
        tk.Label(parent,
            text="TIMELINE  —  drag to move  |  drag edges to resize  |  scroll wheel to zoom",
            font=FONT_SMALL, bg=BG_DARK, fg=TEXT_DIM).pack(anchor=tk.W, padx=4)

        tl_frame = tk.Frame(parent, bg=TIMELINE_BG,
            highlightbackground=BORDER, highlightthickness=1)
        tl_frame.pack(fill=tk.X, pady=(4, 0))

        self.timeline = tk.Canvas(tl_frame, height=self.TIMELINE_H,
            bg=TIMELINE_BG, highlightthickness=0)
        self.timeline.pack(fill=tk.X)

        tl_hscroll = tk.Scrollbar(tl_frame, orient=tk.HORIZONTAL,
            bg=BG_INPUT, troughcolor=BG_INPUT)
        tl_hscroll.pack(fill=tk.X)
        self.timeline.config(xscrollcommand=tl_hscroll.set)
        tl_hscroll.config(command=self.timeline.xview)

        self.timeline.bind("<Configure>", lambda e: self._draw_timeline())
        self.timeline.bind("<Button-1>", self._tl_click)
        self.timeline.bind("<B1-Motion>", self._tl_drag)
        self.timeline.bind("<ButtonRelease-1>", self._tl_release)
        self.timeline.bind("<MouseWheel>", self._tl_zoom_scroll)
        self.timeline.bind("<Button-3>", self._tl_right_click)  # Right-click = delete caption

    # ── Playback ──────────────────────────────────────────────────────────────

    def _show_frame(self, t: float):
        """
        Display frame letterboxed/pillarboxed inside the canvas.
        Never crops — always fits the whole frame with black bars if needed.
        """
        if not self.reader:
            return
        try:
            # Get actual canvas size (may have been resized by user)
            cw = self.preview_canvas.winfo_width()
            ch = self.preview_canvas.winfo_height()
            if cw < 10 or ch < 10:
                cw, ch = self.PREVIEW_W, self.MAX_PREVIEW_H

            # Get raw frame at proxy resolution
            raw = self.reader.get_frame(t)
            fw, fh = raw.size

            # Scale to fit inside canvas maintaining aspect ratio (letterbox)
            scale = min(cw / fw, ch / fh)
            new_w = int(fw * scale)
            new_h = int(fh * scale)
            resized = raw.resize((new_w, new_h), Image.BILINEAR)

            # Place on black background centered
            bg = Image.new("RGB", (cw, ch), (0, 0, 0))
            x_off = (cw - new_w) // 2
            y_off = (ch - new_h) // 2
            bg.paste(resized, (x_off, y_off))

            # Overlay caption text
            bg = self._overlay_caption(bg, t)

            photo = ImageTk.PhotoImage(bg)
            self._frame_img = photo
            self.preview_canvas.delete("all")
            self.preview_canvas.create_image(0, 0, anchor=tk.NW, image=photo)
        except Exception as e:
            pass

    def _overlay_caption(self, img: Image.Image, t: float) -> Image.Image:
        """Draw active caption on the preview frame."""
        active = [c for c in self.captions if c.start <= t <= c.end]
        if not active:
            return img

        draw = ImageDraw.Draw(img)
        w, h = img.size
        text = active[0].text.upper()
        font_size = max(16, w // 16)
        y_pos = int(h * 0.78)

        try:
            from pipeline.captions import find_best_font
            fp = find_best_font()
            font = ImageFont.truetype(fp, font_size) if fp else ImageFont.load_default()
        except Exception:
            font = ImageFont.load_default()

        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        x = (w - tw) // 2

        for dx, dy in [(-2,-2),(2,-2),(-2,2),(2,2),(0,-3),(0,3),(-3,0),(3,0)]:
            draw.text((x+dx, y_pos+dy), text, font=font, fill=(0, 0, 0))

        col = (255, 230, 0) if not active[0].is_uncertain else (255, 140, 0)
        draw.text((x, y_pos), text, font=font, fill=col)
        return img

    def _on_scrub(self, val):
        """Throttled scrub handler — only extract frame every 80ms."""
        t = float(val)
        was_playing = self.is_playing

        # Stop audio while scrubbing — restart when released
        if was_playing:
            self._stop_audio()
            self.is_playing = False
            self.play_btn.config(text="▶")

        self.playhead_t = t
        self._update_time_label(t)
        self._draw_timeline()

        now = time.time()
        if now - self._last_scrub > 0.08:
            self._last_scrub = now
            self._show_frame(t)
            if self.reader:
                nearby = [round(t + i * 0.5, 2) for i in range(-2, 6)
                          if 0 <= t + i * 0.5 <= self.duration]
                self.reader.prefetch(nearby)

    def _seek(self, delta: float):
        t = max(0.0, min(self.playhead_t + delta, self.duration))
        self.playhead_t = t
        self.scrub_var.set(t)
        self._show_frame(t)
        self._update_time_label(t)
        self._draw_timeline()
        # If playing, restart audio from new position
        if self.is_playing:
            self._stop_audio()
            self._start_audio(t)

    def _toggle_play(self):
        if self.is_playing:
            self._stop_audio()
            self.is_playing = False
            self.play_btn.config(text="▶")
        else:
            self.is_playing = True
            self.play_btn.config(text="⏸")
            self._start_audio(self.playhead_t)
            threading.Thread(target=self._play_loop, daemon=True).start()

    def _start_audio(self, from_t: float):
        """Start audio playback from given timestamp using sounddevice."""
        if not AUDIO_OK or not self._audio_path:
            return
        try:
            self._stop_audio()
            # Load audio file
            data, samplerate = sf.read(self._audio_path, dtype='float32', always_2d=True)
            # Seek to from_t
            start_frame = int(from_t * samplerate)
            start_frame = max(0, min(start_frame, len(data) - 1))
            self._audio_data     = data[start_frame:]
            self._audio_sr       = samplerate
            self._audio_offset   = from_t
            self._audio_start_wall = time.time()
            self._audio_playing  = True
            self._audio_frame    = 0   # frames played so far by callback

            def callback(outdata, frames, time_info, status):
                if not self._audio_playing:
                    outdata[:] = 0
                    raise sd.CallbackStop()
                chunk = self._audio_data[self._audio_frame: self._audio_frame + frames]
                if len(chunk) == 0:
                    outdata[:] = 0
                    self._audio_playing = False
                    raise sd.CallbackStop()
                if len(chunk) < frames:
                    outdata[:len(chunk)] = chunk * self._volume
                    outdata[len(chunk):] = 0
                    self._audio_playing = False
                    raise sd.CallbackStop()
                else:
                    outdata[:] = chunk * self._volume
                self._audio_frame += frames

            self._sd_stream = sd.OutputStream(
                samplerate=samplerate,
                channels=data.shape[1],
                callback=callback,
                dtype='float32'
            )
            self._sd_stream.start()
        except Exception as e:
            print(f"[audio] start error: {e}")

    def _stop_audio(self):
        """Stop sounddevice audio stream."""
        self._audio_playing = False
        try:
            if hasattr(self, '_sd_stream') and self._sd_stream:
                self._sd_stream.stop()
                self._sd_stream.close()
                self._sd_stream = None
        except Exception:
            pass

    def _get_audio_position(self) -> float:
        """Get current audio playback position in seconds."""
        if not AUDIO_OK or not getattr(self, '_audio_playing', False):
            return self.playhead_t
        try:
            frames_played = getattr(self, '_audio_frame', 0)
            sr = getattr(self, '_audio_sr', 44100)
            return self._audio_offset + frames_played / sr
        except Exception:
            return self.playhead_t

    def _play_loop(self):
        """
        Video playback loop synced to audio position.
        Audio drives the clock — video frames follow the audio timestamp.
        This prevents audio/video drift.
        """
        target_fps = 20
        interval = 1.0 / target_fps

        while self.is_playing and self.playhead_t < self.duration:
            t_start = time.time()

            # Use audio position as the clock (if available), else advance manually
            if AUDIO_OK and self._audio_path and getattr(self, '_audio_playing', False):
                t = self._get_audio_position()
            else:
                t = self.playhead_t + interval

            if t >= self.duration:
                t = self.duration
                self.is_playing = False
                self._stop_audio()

            self.playhead_t = t
            self.after(0, lambda _t=t: self._sync_play(_t))

            elapsed = time.time() - t_start
            time.sleep(max(0.0, interval - elapsed))

        self.after(0, lambda: self.play_btn.config(text="▶"))

    def _sync_play(self, t: float):
        self.scrub_var.set(t)
        self._show_frame(t)
        self._update_time_label(t)
        self._draw_timeline()

    def _on_volume_change(self, val):
        """Volume slider callback — takes effect on next play."""
        self._volume = float(val)
        # Volume is applied in the callback directly so no extra call needed

    def _update_time_label(self, t: float):
        def fmt(s):
            return f"{int(s//60)}:{s%60:05.2f}"
        self.time_label.config(text=f"{fmt(t)} / {fmt(self.duration)}")

    # ── Caption List ──────────────────────────────────────────────────────────

    def _refresh_list(self):
        self.cap_listbox.delete(0, tk.END)
        for i, cap in enumerate(self.captions):
            prefix = "[?] " if cap.is_uncertain else "    "
            label = f"{prefix}{self._fmt_t(cap.start)}  {cap.text[:22]}"
            self.cap_listbox.insert(tk.END, label)
            self.cap_listbox.itemconfig(i,
                fg=CAPTION_LOW if cap.is_uncertain else TEXT_BRIGHT)

    def _on_list_select(self, event=None):
        sel = self.cap_listbox.curselection()
        if not sel:
            return
        idx = sel[0]
        self.selected_idx = idx
        self._seek(self.captions[idx].start - self.playhead_t)
        self._draw_timeline()

    def _edit_selected(self, event=None):
        sel = self.cap_listbox.curselection()
        idx = sel[0] if sel else self.selected_idx
        if not (0 <= idx < len(self.captions)):
            return
        cap = self.captions[idx]
        new_text = simpledialog.askstring(
            "Edit Caption", f"Text at {self._fmt_t(cap.start)}:",
            initialvalue=cap.text, parent=self)
        if new_text is not None:
            cap.text = new_text.strip()
            cap.confidence = 0.0   # Mark as manually edited
            self._refresh_list()
            self._draw_timeline()
            self._show_frame(self.playhead_t)

    def _delete_selected(self, event=None):
        sel = self.cap_listbox.curselection()
        idx = sel[0] if sel else self.selected_idx
        if not (0 <= idx < len(self.captions)):
            return
        del self.captions[idx]
        self.selected_idx = -1
        self._refresh_list()
        self._draw_timeline()

    def _add_at_cursor(self):
        t = self.playhead_t
        cap = Caption("NEW", t, min(t + 1.5, self.duration), confidence=0.0)
        self.captions.append(cap)
        self.captions.sort(key=lambda c: c.start)
        self._refresh_list()
        self._draw_timeline()
        idx = self.captions.index(cap)
        self.cap_listbox.selection_clear(0, tk.END)
        self.cap_listbox.selection_set(idx)
        self.selected_idx = idx
        self._edit_selected()

    def _rerun_whisper(self):
        """Re-run Whisper and merge results — shown via overlay again."""
        if not messagebox.askyesno("Re-run Whisper",
            "This will re-run Whisper and add new suggestions.\n"
            "Your manually edited captions will be kept.\n\nContinue?",
            parent=self):
            return
        self.overlay = LoadingOverlay(self)
        self.overlay.set_text(
            "WHISPER IS ANALYZING YOUR CLIP",
            "Please stand by — transcribing speech.\nDo not close this window."
        )
        threading.Thread(target=self._run_whisper_merge, daemon=True).start()

    def _run_whisper_merge(self):
        try:
            from pipeline.transcribe import transcribe_audio, load_model
            model = self.whisper_model or load_model("base")
            words = transcribe_audio(self.video_path, model=model,
                progress_callback=lambda m: self.after(0,
                    lambda: self.overlay.set_text("WHISPER IS ANALYZING...", m)))
            new_caps = [Caption.from_word(w) for w in words if w.text.strip()]
            # Keep manual captions, add new Whisper ones
            manual = [c for c in self.captions if c.confidence == 0.0]
            merged = sorted(manual + new_caps, key=lambda c: c.start)
            self.captions = merged
            self._save_captions_silent()
        except Exception as e:
            self.after(0, lambda: messagebox.showerror("Whisper Error", str(e)))
        self.after(0, self._finish_rerun)

    def _finish_rerun(self):
        self.overlay.destroy()
        self._refresh_list()
        self._draw_timeline()
        self._set_status(f"Whisper complete — {len(self.captions)} captions")

    # ── Timeline ──────────────────────────────────────────────────────────────

    def _t_to_px(self, t: float) -> float:
        return self.TIMELINE_PAD + (t - self._tl_offset) * self._tl_zoom

    def _px_to_t(self, x: float) -> float:
        return (x - self.TIMELINE_PAD) / self._tl_zoom + self._tl_offset

    def _draw_timeline(self):
        tl = self.timeline
        tl.delete("all")
        w = max(tl.winfo_width(), 800)
        h = self.TIMELINE_H

        tl.create_rectangle(0, 0, w, h, fill=TIMELINE_BG, outline="")
        ruler_h = 18
        tl.create_rectangle(0, 0, w, ruler_h, fill="#0f0f14", outline="")

        vis = (w - self.TIMELINE_PAD * 2) / self._tl_zoom
        if vis < 15:      tick = 0.5
        elif vis < 30:    tick = 1.0
        elif vis < 60:    tick = 2.0
        elif vis < 120:   tick = 5.0
        else:             tick = 10.0

        t = 0.0
        while t <= self.duration:
            x = self._t_to_px(t)
            if self.TIMELINE_PAD <= x <= w:
                major = (round(t / tick) % 5 == 0)
                th = 12 if major else 5
                tl.create_line(x, ruler_h-th, x, ruler_h,
                    fill=ACCENT_DIM if major else BORDER, width=1)
                if major:
                    tl.create_text(x, ruler_h-th-2, text=self._fmt_t(t),
                        font=FONT_SMALL, fill=TEXT_DIM, anchor=tk.S)
            t = round(t + tick, 6)

        cy1 = ruler_h + 8
        cy2 = ruler_h + 8 + self.CAPTION_ROW_H

        for i, cap in enumerate(self.captions):
            x1 = self._t_to_px(cap.start)
            x2 = self._t_to_px(cap.end)
            if x2 < self.TIMELINE_PAD or x1 > w:
                continue
            x1c = max(x1, self.TIMELINE_PAD)
            x2c = min(x2, w - 4)

            sel = (i == self.selected_idx)
            fill = CAPTION_LOW if cap.is_uncertain else CAPTION_COL
            tl.create_rectangle(x1c, cy1, x2c, cy2,
                fill=fill, outline="#ffffff" if sel else "#222",
                width=2 if sel else 1,
                tags=(f"cap_{i}", "caption"))

            hw = 7
            tl.create_rectangle(x1c, cy1, x1c+hw, cy2,
                fill="#000", outline="", tags=(f"lh_{i}",))
            tl.create_rectangle(x2c-hw, cy1, x2c, cy2,
                fill="#000", outline="", tags=(f"rh_{i}",))

            bw = x2c - x1c
            if bw > 20:
                label = cap.text[:max(1, int(bw / 7))]
                tl.create_text((x1c+x2c)/2, (cy1+cy2)/2,
                    text=label, font=FONT_SMALL, fill=BG_DARK)

        px = self._t_to_px(self.playhead_t)
        tl.create_line(px, 0, px, h, fill=PLAYHEAD, width=2)
        tl.create_polygon(px-6, 0, px+6, 0, px, 10, fill=PLAYHEAD, outline="")

    def _tl_click(self, event):
        x, y = event.x, event.y
        items = self.timeline.find_overlapping(x-3, y-3, x+3, y+3)
        for item in reversed(items):
            tags = self.timeline.gettags(item)
            for tag in tags:
                if tag.startswith("lh_"):
                    idx = int(tag[3:])
                    c = self.captions[idx]
                    self._drag_state = {"idx": idx, "mode": "left",
                        "start_x": x, "os": c.start, "oe": c.end}
                    self.selected_idx = idx
                    self._refresh_list()
                    return
                if tag.startswith("rh_"):
                    idx = int(tag[3:])
                    c = self.captions[idx]
                    self._drag_state = {"idx": idx, "mode": "right",
                        "start_x": x, "os": c.start, "oe": c.end}
                    self.selected_idx = idx
                    self._refresh_list()
                    return
                if tag.startswith("cap_"):
                    idx = int(tag[4:])
                    c = self.captions[idx]
                    self._drag_state = {"idx": idx, "mode": "move",
                        "start_x": x, "os": c.start, "oe": c.end}
                    self.selected_idx = idx
                    self._refresh_list()
                    return

        t = max(0.0, min(self._px_to_t(x), self.duration))
        self.playhead_t = t
        self.scrub_var.set(t)
        self._show_frame(t)
        self._update_time_label(t)
        self._draw_timeline()

    def _tl_drag(self, event):
        if not self._drag_state:
            return
        ds = self._drag_state
        dt = (event.x - ds["start_x"]) / self._tl_zoom
        cap = self.captions[ds["idx"]]
        dur = ds["oe"] - ds["os"]

        if ds["mode"] == "move":
            ns = max(0.0, ds["os"] + dt)
            ne = ns + dur
            if ne <= self.duration:
                cap.start, cap.end = round(ns, 3), round(ne, 3)
        elif ds["mode"] == "left":
            cap.start = round(max(0.0, min(ds["os"] + dt, ds["oe"] - 0.1)), 3)
        elif ds["mode"] == "right":
            cap.end = round(max(ds["os"] + 0.1, min(ds["oe"] + dt, self.duration)), 3)

        self._draw_timeline()

    def _tl_release(self, event):
        if self._drag_state:
            self.captions.sort(key=lambda c: c.start)
            self._drag_state = None
            self._refresh_list()
            self._draw_timeline()

    def _tl_zoom_scroll(self, event):
        factor = 1.12 if event.delta > 0 else 0.89
        self._tl_zoom = max(15.0, min(500.0, self._tl_zoom * factor))
        self._draw_timeline()

    def _tl_right_click(self, event):
        """Right-click on a caption block → context menu with Delete and Edit."""
        x, y = event.x, event.y
        items = self.timeline.find_overlapping(x-3, y-3, x+3, y+3)
        clicked_idx = None
        for item in reversed(items):
            for tag in self.timeline.gettags(item):
                if tag.startswith("cap_"):
                    clicked_idx = int(tag[4:])
                    break
            if clicked_idx is not None:
                break

        if clicked_idx is None:
            return  # Clicked empty space — do nothing

        # Select it first
        self.selected_idx = clicked_idx
        self._refresh_list()
        self._draw_timeline()

        # Show context menu
        menu = tk.Menu(self, tearoff=0, bg=BG_CARD, fg=TEXT_BRIGHT,
            activebackground=ACCENT_DIM, activeforeground=TEXT_BRIGHT,
            font=FONT_SMALL, bd=0, relief="flat")
        menu.add_command(label="✏  Edit text",
            command=self._edit_selected)
        menu.add_separator()
        menu.add_command(label="🗑  Delete caption",
            foreground=ERROR_RED,
            command=self._delete_selected)
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()

    # ── Save / Export ─────────────────────────────────────────────────────────

    def _save_captions(self):
        self._save_captions_silent()
        self._set_status(f"Saved {len(self.captions)} captions")

    def _save_captions_silent(self):
        try:
            json_path = Path(self.video_path).with_suffix(".captions.json")
            json_path.write_text(
                json.dumps([c.to_dict() for c in self.captions],
                           indent=2, ensure_ascii=False),
                encoding="utf-8")
        except Exception as e:
            print(f"[editor] Save failed: {e}")

    def _export(self):
        if not self.captions:
            messagebox.showwarning("No captions", "Add captions first.", parent=self)
            return
        self._save_captions_silent()

        out_path = filedialog.asksaveasfilename(
            parent=self,
            defaultextension=".mp4",
            initialfile=Path(self.video_path).stem + "_captions.mp4",
            filetypes=[("MP4", "*.mp4")])
        if not out_path:
            return

        self._set_status("Exporting...")
        overlay = LoadingOverlay(self)
        overlay.set_text("EXPORTING VIDEO",
            "Burning captions onto original quality video.\nPlease wait...")

        def run():
            try:
                from pipeline.captions import (
                    CaptionStyle, find_best_font, escape_ffmpeg,
                    get_video_dimensions, build_caption_filters)
                from pipeline.transcribe import Word, build_caption_groups

                words  = [Word(c.text, c.start, c.end, c.confidence)
                          for c in self.captions]
                style  = CaptionStyle(font_size=80, position_y_ratio=0.78)
                style.font_path = find_best_font()
                _, height = get_video_dimensions(self.video_path)
                groups  = build_caption_groups(words, max_words=1, max_duration=2.0)
                filters = build_caption_filters(groups, height, style)

                if not filters:
                    self.after(0, lambda: messagebox.showinfo(
                        "Nothing to export", "No captions to burn.", parent=self))
                    return

                cmd = [
                    "ffmpeg", "-y", "-i", self.video_path,
                    "-vf", ",".join(filters),
                    "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                    "-c:a", "copy", out_path
                ]
                r = subprocess.run(cmd, capture_output=True, text=True)

                if r.returncode == 0:
                    self.after(0, lambda: messagebox.showinfo(
                        "Done!", f"Exported to:\n{out_path}", parent=self))
                    self.after(0, lambda: self._set_status(
                        f"✓ Exported → {Path(out_path).name}"))
                else:
                    self.after(0, lambda: messagebox.showerror(
                        "Export Failed", r.stderr[-400:], parent=self))
            except Exception as e:
                self.after(0, lambda: messagebox.showerror(
                    "Error", str(e), parent=self))
            finally:
                self.after(0, overlay.destroy)

        threading.Thread(target=run, daemon=True).start()

    # ── Cleanup ───────────────────────────────────────────────────────────────

    def destroy(self):
        self.is_playing = False
        self._stop_audio()
        # Clean up temp files
        for path in [self.proxy_path, self._audio_path]:
            if path and os.path.exists(path):
                try:
                    os.remove(path)
                except Exception:
                    pass
        super().destroy()

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _probe_duration(self, path: str) -> float:
        r = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json",
             "-show_format", path],
            capture_output=True, text=True)
        try:
            return float(json.loads(r.stdout)["format"]["duration"])
        except Exception:
            return 120.0

    def _fmt_t(self, t: float) -> str:
        return f"{int(t//60)}:{t%60:05.2f}"

    def _set_status(self, msg: str):
        try:
            self.status_label.config(text=msg)
        except tk.TclError:
            pass

    def _btn(self, parent, text, cmd, color, font=FONT_SMALL, padx=10, pady=6):
        b = tk.Button(parent, text=text, command=cmd,
            bg=BG_INPUT, fg=color,
            activebackground=color, activeforeground=BG_DARK,
            font=font, relief="flat", bd=0, padx=padx, pady=pady,
            cursor="hand2", highlightbackground=color, highlightthickness=1)
        b.bind("<Enter>", lambda e: b.config(bg=color, fg=BG_DARK))
        b.bind("<Leave>", lambda e: b.config(bg=BG_INPUT, fg=color))
        return b


# ── Launcher ──────────────────────────────────────────────────────────────────

def open_editor(parent, video_path: str, whisper_model=None):
    editor = CaptionEditor(parent, video_path, whisper_model)
    editor.grab_set()
    return editor
