"""
gui.py — Clip Processor GUI
Dark gaming aesthetic. Single clip processing, keyword editor, volume-based zoom.
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import os
import sys
import queue
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from processor import run_queue, scan_input
from caption_editor import open_editor
import pipeline.transcribe as transcribe_module

# ── Colors ────────────────────────────────────────────────────────────────────
BG_DARK     = "#0d0d0f"
BG_PANEL    = "#141418"
BG_CARD     = "#1a1a20"
BG_INPUT    = "#111115"
ACCENT      = "#00e5ff"
ACCENT_DIM  = "#007a8a"
SUCCESS     = "#00ff7f"
WARNING     = "#ffaa00"
ERROR_RED   = "#ff4444"
CAPTION_COL = "#FFE600"
TEXT_BRIGHT = "#f0f0f5"
TEXT_DIM    = "#6a6a7a"
BORDER      = "#2a2a35"

FONT_TITLE  = ("Consolas", 20, "bold")
FONT_HEAD   = ("Consolas", 11, "bold")
FONT_BODY   = ("Consolas", 10)
FONT_SMALL  = ("Consolas", 9)
FONT_LOG    = ("Consolas", 9)


class ClipProcessorApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("CLIP PROCESSOR")
        self.geometry("1060x800")
        self.minsize(860, 660)
        self.configure(bg=BG_DARK)

        self.queued_files: list = []
        self.log_queue = queue.Queue()
        self.stop_event = threading.Event()
        self.processing = False

        self._setup_styles()
        self._build_header()
        self._build_main()
        self._build_log_panel()
        self._poll_log_queue()

    # ── Styles ────────────────────────────────────────────────────────────────
    def _setup_styles(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("Horizontal.TProgressbar",
            background=ACCENT, troughcolor=BG_INPUT,
            bordercolor=BORDER, lightcolor=ACCENT, darkcolor=ACCENT_DIM)
        style.configure("TCombobox",
            fieldbackground=BG_INPUT, background=BG_INPUT,
            foreground=TEXT_BRIGHT, selectbackground=ACCENT_DIM)

    # ── Header ────────────────────────────────────────────────────────────────
    def _build_header(self):
        hdr = tk.Frame(self, bg=BG_PANEL, height=56)
        hdr.pack(fill=tk.X)
        hdr.pack_propagate(False)
        tk.Frame(hdr, bg=ACCENT, width=4).pack(side=tk.LEFT, fill=tk.Y)
        tk.Label(hdr, text="◈ CLIP PROCESSOR",
            font=FONT_TITLE, bg=BG_PANEL, fg=ACCENT).pack(side=tk.LEFT, padx=16)
        tk.Label(hdr, text="DEAD-SPACE REMOVER  •  SHOUT ZOOM  •  WHISPER CAPTIONS",
            font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_DIM).pack(side=tk.LEFT, padx=4)

    # ── Main Layout ───────────────────────────────────────────────────────────
    def _build_main(self):
        main = tk.Frame(self, bg=BG_DARK)
        main.pack(fill=tk.BOTH, expand=True, padx=12, pady=8)

        left = tk.Frame(main, bg=BG_DARK)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))
        self._build_drop_zone(left)
        self._build_queue_panel(left)

        right = tk.Frame(main, bg=BG_DARK, width=320)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(6, 0))
        right.pack_propagate(False)
        self._build_settings_panel(right)
        self._build_keywords_panel(right)
        self._build_output_panel(right)
        self._build_controls(right)
        self._build_progress(right)

    # ── Drop Zone ─────────────────────────────────────────────────────────────
    def _build_drop_zone(self, parent):
        frame = tk.Frame(parent, bg=BG_CARD,
            highlightbackground=ACCENT_DIM, highlightthickness=1)
        frame.pack(fill=tk.X, pady=(0, 6))

        tk.Label(frame, text="⬇  DROP CLIPS HERE  ⬇",
            font=("Consolas", 12, "bold"), bg=BG_CARD, fg=ACCENT, pady=10).pack()
        tk.Label(frame, text="MP4  MOV  MKV  AVI  WEBM",
            font=FONT_SMALL, bg=BG_CARD, fg=TEXT_DIM).pack()

        btn_row = tk.Frame(frame, bg=BG_CARD)
        btn_row.pack(pady=10)
        self._btn(btn_row, "ADD FILES", self._browse_files, ACCENT).pack(side=tk.LEFT, padx=4)
        self._btn(btn_row, "ADD FOLDER", self._browse_folder, ACCENT_DIM).pack(side=tk.LEFT, padx=4)

    # ── Queue Panel ───────────────────────────────────────────────────────────
    def _build_queue_panel(self, parent):
        frame = tk.Frame(parent, bg=BG_CARD,
            highlightbackground=BORDER, highlightthickness=1)
        frame.pack(fill=tk.BOTH, expand=True)

        hdr = tk.Frame(frame, bg=BG_CARD)
        hdr.pack(fill=tk.X, padx=10, pady=(8, 4))
        tk.Label(hdr, text="QUEUE", font=FONT_HEAD, bg=BG_CARD, fg=ACCENT).pack(side=tk.LEFT)
        self.queue_count = tk.Label(hdr, text="0 clips", font=FONT_SMALL, bg=BG_CARD, fg=TEXT_DIM)
        self.queue_count.pack(side=tk.LEFT, padx=8)
        self._btn(hdr, "CLEAR", self._clear_queue, ERROR_RED, font=FONT_SMALL, pady=2).pack(side=tk.RIGHT)

        lf = tk.Frame(frame, bg=BG_CARD)
        lf.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))
        scroll = tk.Scrollbar(lf, bg=BG_INPUT, troughcolor=BG_INPUT)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.queue_lb = tk.Listbox(lf,
            bg=BG_INPUT, fg=TEXT_BRIGHT,
            selectbackground=ACCENT_DIM, font=FONT_LOG,
            borderwidth=0, highlightthickness=0, yscrollcommand=scroll.set)
        self.queue_lb.pack(fill=tk.BOTH, expand=True)
        scroll.config(command=self.queue_lb.yview)
        self.queue_lb.bind("<Delete>", self._remove_selected)
        self.queue_lb.bind("<Double-Button-1>", self._open_editor_for_selected)

        # Edit captions button
        edit_row = tk.Frame(frame, bg=BG_CARD)
        edit_row.pack(fill=tk.X, padx=8, pady=(0, 8))
        self._btn(edit_row, "✏ EDIT CAPTIONS FOR SELECTED CLIP",
            self._open_editor_for_selected, CAPTION_COL,
            font=FONT_SMALL, pady=5).pack(fill=tk.X)

    # ── Settings Panel ────────────────────────────────────────────────────────
    def _build_settings_panel(self, parent):
        frame = self._card(parent, "⚙  SETTINGS")

        # ── Whisper model picker ──
        tk.Label(frame, text="Whisper Model", font=FONT_SMALL,
            bg=BG_CARD, fg=TEXT_DIM).pack(anchor=tk.W, padx=10)

        self.model_var = tk.StringVar(value="large-v3")
        model_hints = {
            "tiny":     "fastest, least accurate",
            "base":     "fast, decent English",
            "small":    "good balance",
            "medium":   "better on mixed languages",
            "large-v3": "best for Darija + English ✓",
        }
        box = ttk.Combobox(frame, textvariable=self.model_var,
            values=list(model_hints.keys()), state="readonly", width=16)
        box.pack(anchor=tk.W, padx=10, pady=(2, 2))
        self.model_hint = tk.Label(frame,
            text="→ best for Darija + English ✓",
            font=FONT_SMALL, bg=BG_CARD, fg=ACCENT)
        self.model_hint.pack(anchor=tk.W, padx=10, pady=(0, 8))
        box.bind("<<ComboboxSelected>>", lambda e: self.model_hint.config(
            text=f"→ {model_hints.get(self.model_var.get(), '')}",
            fg=ACCENT if self.model_var.get() == "large-v3" else TEXT_DIM))

        # ── Other sliders ──
        self._slider(frame, "Silence Threshold (dB)", "silence_thresh", -50, -15, -35)
        self._slider(frame, "Motion Threshold", "motion_thresh", 2, 20, 8)

        # ── Confidence slider with toggle ──
        self.use_confidence = tk.BooleanVar(value=True)
        conf_check_row = tk.Frame(frame, bg=BG_CARD)
        conf_check_row.pack(fill=tk.X, padx=10, pady=(4, 0))
        tk.Checkbutton(conf_check_row,
            text="Caption Confidence Filter",
            variable=self.use_confidence,
            bg=BG_CARD, fg=TEXT_BRIGHT, selectcolor=BG_INPUT,
            activebackground=BG_CARD, activeforeground=ACCENT,
            font=FONT_SMALL, bd=0, highlightthickness=0,
            command=lambda: self._toggle_confidence_ui()
        ).pack(side=tk.LEFT)
        tk.Label(conf_check_row, text="(uncheck = show all words)",
            font=FONT_SMALL, bg=BG_CARD, fg=TEXT_DIM).pack(side=tk.LEFT, padx=4)

        self.conf_frame = tk.Frame(frame, bg=BG_CARD)
        self.conf_frame.pack(fill=tk.X, padx=10, pady=(2, 2))
        self.confidence_var = tk.DoubleVar(value=75)
        conf_val = tk.Label(self.conf_frame, text="75", font=FONT_SMALL,
            bg=BG_CARD, fg=ACCENT, width=4)
        conf_val.pack(side=tk.RIGHT)

        self.conf_hint = tk.Label(frame, font=FONT_SMALL, bg=BG_CARD,
            fg=TEXT_DIM, justify=tk.LEFT)
        self.conf_hint.pack(anchor=tk.W, padx=10, pady=(0, 8))

        def on_conf_change(v):
            val = int(float(v))
            conf_val.config(text=str(val))
            if val <= 45:
                hint, col = "shows everything incl. guesses", WARNING
            elif val <= 60:
                hint, col = "shows most words, some errors", WARNING
            elif val <= 70:
                hint, col = "balanced — decent starting point", TEXT_DIM
            elif val <= 80:
                hint, col = "recommended for Darija mix ✓", SUCCESS
            elif val <= 88:
                hint, col = "strict — skips unclear words", TEXT_DIM
            else:
                hint, col = "very strict — few captions shown", ERROR_RED
            self.conf_hint.config(text=f"→ {hint}", fg=col)

        tk.Scale(self.conf_frame, variable=self.confidence_var, from_=30, to=95,
            orient=tk.HORIZONTAL, bg=BG_CARD, fg=TEXT_DIM,
            troughcolor=BG_INPUT, highlightthickness=0,
            sliderrelief="flat", bd=0, showvalue=False,
            command=on_conf_change,
        ).pack(fill=tk.X, expand=True, side=tk.LEFT)

        on_conf_change(75)

    # ── Keywords Panel ────────────────────────────────────────────────────────
    def _build_keywords_panel(self, parent):
        frame = self._card(parent, "🎤  YOUR KEYWORDS")

        tk.Label(frame,
            text="One phrase per line. Zoom triggers on these\nAND whenever you shout (volume spike).",
            font=FONT_SMALL, bg=BG_CARD, fg=TEXT_DIM, justify=tk.LEFT).pack(
            anchor=tk.W, padx=10, pady=(0, 6))

        kf = tk.Frame(frame, bg=BG_CARD)
        kf.pack(fill=tk.X, padx=10, pady=(0, 6))

        scroll = tk.Scrollbar(kf, bg=BG_INPUT, troughcolor=BG_INPUT)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)

        self.keyword_text = tk.Text(kf,
            height=7, bg=BG_INPUT, fg=ACCENT,
            insertbackground=ACCENT, font=FONT_LOG,
            borderwidth=0, highlightthickness=0,
            yscrollcommand=scroll.set)
        self.keyword_text.pack(fill=tk.X)
        scroll.config(command=self.keyword_text.yview)

        # Populate with current phrases
        for phrase in transcribe_module.CUSTOM_PHRASES:
            self.keyword_text.insert(tk.END, phrase + "\n")

        self._btn(frame, "SAVE KEYWORDS", self._save_keywords, SUCCESS,
            font=FONT_SMALL, pady=4).pack(anchor=tk.W, padx=10, pady=(0, 8))

    def _toggle_confidence_ui(self):
        """Enable/disable confidence slider based on checkbox."""
        state = "normal" if self.use_confidence.get() else "disabled"
        for child in self.conf_frame.winfo_children():
            try:
                child.config(state=state)
            except Exception:
                pass
        if self.use_confidence.get():
            self.conf_hint.config(text=self.conf_hint.cget("text"))
        else:
            self.conf_hint.config(text="→ all words shown, no filtering", fg=WARNING)

    def _save_keywords(self):
        raw = self.keyword_text.get("1.0", tk.END)
        phrases = [line.strip().lower() for line in raw.splitlines() if line.strip()]
        transcribe_module.CUSTOM_PHRASES[:] = phrases
        self._log(f"✓ Saved {len(phrases)} keywords", "success")

    # ── Output Panel ──────────────────────────────────────────────────────────
    def _build_output_panel(self, parent):
        frame = self._card(parent, "📁  OUTPUT FOLDER")
        self.output_var = tk.StringVar(
            value=os.path.join(os.path.expanduser("~"), "ClipOutput"))
        row = tk.Frame(frame, bg=BG_CARD)
        row.pack(fill=tk.X, padx=10, pady=(0, 8))
        tk.Entry(row, textvariable=self.output_var,
            bg=BG_INPUT, fg=TEXT_BRIGHT, insertbackground=ACCENT,
            font=FONT_SMALL, relief="flat", bd=4).pack(side=tk.LEFT, fill=tk.X, expand=True)
        self._btn(row, "…", self._browse_output, ACCENT_DIM,
            font=FONT_SMALL, padx=6, pady=4).pack(side=tk.RIGHT, padx=(4, 0))

    # ── Controls ──────────────────────────────────────────────────────────────
    def _build_controls(self, parent):
        frame = tk.Frame(parent, bg=BG_DARK)
        frame.pack(fill=tk.X, pady=6)
        self.start_btn = self._btn(frame, "▶  START", self._start,
            ACCENT, font=("Consolas", 12, "bold"), pady=10)
        self.start_btn.pack(fill=tk.X, pady=(0, 4))
        self.stop_btn = self._btn(frame, "■  STOP", self._stop,
            ERROR_RED, font=FONT_HEAD, pady=7)
        self.stop_btn.pack(fill=tk.X)
        self.stop_btn.config(state="disabled")

    # ── Progress ──────────────────────────────────────────────────────────────
    def _build_progress(self, parent):
        frame = self._card(parent, "📊  PROGRESS")
        self.prog_var = tk.DoubleVar(value=0)
        ttk.Progressbar(frame, variable=self.prog_var, maximum=100,
            style="Horizontal.TProgressbar").pack(fill=tk.X, padx=10, pady=(0, 4))
        self.prog_label = tk.Label(frame, text="Idle",
            font=FONT_SMALL, bg=BG_CARD, fg=TEXT_DIM)
        self.prog_label.pack(anchor=tk.W, padx=10, pady=(0, 8))

    # ── Log Panel ─────────────────────────────────────────────────────────────
    def _build_log_panel(self):
        frame = tk.Frame(self, bg=BG_PANEL,
            highlightbackground=BORDER, highlightthickness=1)
        frame.pack(fill=tk.X, side=tk.BOTTOM, padx=12, pady=(0, 8))

        hdr = tk.Frame(frame, bg=BG_PANEL)
        hdr.pack(fill=tk.X, padx=8, pady=(4, 0))
        tk.Label(hdr, text="LOG", font=FONT_HEAD, bg=BG_PANEL, fg=ACCENT).pack(side=tk.LEFT)
        self._btn(hdr, "CLEAR", self._clear_log, TEXT_DIM,
            font=FONT_SMALL, pady=2).pack(side=tk.RIGHT)

        lf = tk.Frame(frame, bg=BG_PANEL)
        lf.pack(fill=tk.X, padx=8, pady=(4, 8))
        scroll = tk.Scrollbar(lf, bg=BG_INPUT)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text = tk.Text(lf, height=7, bg=BG_INPUT, fg="#aaffcc",
            font=FONT_LOG, borderwidth=0, highlightthickness=0,
            state="disabled", wrap=tk.WORD, yscrollcommand=scroll.set)
        self.log_text.pack(fill=tk.X)
        scroll.config(command=self.log_text.yview)
        self.log_text.tag_config("error", foreground=ERROR_RED)
        self.log_text.tag_config("success", foreground=SUCCESS)
        self.log_text.tag_config("warn", foreground=WARNING)
        self.log_text.tag_config("info", foreground=ACCENT)

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _card(self, parent, title):
        outer = tk.Frame(parent, bg=BG_CARD,
            highlightbackground=BORDER, highlightthickness=1)
        outer.pack(fill=tk.X, pady=(0, 6))
        tk.Label(outer, text=title, font=FONT_HEAD,
            bg=BG_CARD, fg=ACCENT).pack(anchor=tk.W, padx=10, pady=(8, 4))
        tk.Frame(outer, bg=BORDER, height=1).pack(fill=tk.X, padx=10, pady=(0, 6))
        return outer

    def _btn(self, parent, text, cmd, color, font=FONT_HEAD, padx=12, pady=7, **kw):
        b = tk.Button(parent, text=text, command=cmd,
            bg=BG_INPUT, fg=color, activebackground=color, activeforeground=BG_DARK,
            font=font, relief="flat", bd=0, padx=padx, pady=pady,
            cursor="hand2", highlightbackground=color, highlightthickness=1, **kw)
        b.bind("<Enter>", lambda e: b.config(bg=color, fg=BG_DARK))
        b.bind("<Leave>", lambda e: b.config(bg=BG_INPUT, fg=color))
        return b

    def _slider(self, parent, label, attr, from_, to, default):
        tk.Label(parent, text=label, font=FONT_SMALL,
            bg=BG_CARD, fg=TEXT_DIM).pack(anchor=tk.W, padx=10)
        row = tk.Frame(parent, bg=BG_CARD)
        row.pack(fill=tk.X, padx=10, pady=(2, 8))
        var = tk.DoubleVar(value=default)
        setattr(self, f"{attr}_var", var)
        val_lbl = tk.Label(row, text=str(default),
            font=FONT_SMALL, bg=BG_CARD, fg=ACCENT, width=5)
        val_lbl.pack(side=tk.RIGHT)
        tk.Scale(row, variable=var, from_=from_, to=to,
            orient=tk.HORIZONTAL, bg=BG_CARD, fg=TEXT_DIM,
            troughcolor=BG_INPUT, highlightthickness=0,
            sliderrelief="flat", bd=0, showvalue=False,
            command=lambda v: val_lbl.config(text=f"{float(v):.0f}")
        ).pack(fill=tk.X, expand=True, side=tk.LEFT)

    # ── Queue ─────────────────────────────────────────────────────────────────
    def _add_files(self, paths):
        new = [p for p in scan_input(paths) if p not in self.queued_files]
        self.queued_files.extend(new)
        self._refresh_queue()
        if new:
            self._log(f"Added {len(new)} clip(s)", "info")

    def _open_editor_for_selected(self, event=None):
        """Open caption editor for the currently selected clip."""
        sel = self.queue_lb.curselection()
        if not sel:
            if self.queued_files:
                # Default to first clip if nothing selected
                video_path = self.queued_files[0]
            else:
                messagebox.showinfo("No clip", "Add a clip to the queue first.")
                return
        else:
            video_path = self.queued_files[sel[0]]
        open_editor(self, video_path)

    def _browse_files(self):
        files = filedialog.askopenfilenames(
            filetypes=[("Video", "*.mp4 *.mov *.mkv *.avi *.webm *.m4v"), ("All", "*.*")])
        if files:
            self._add_files(list(files))

    def _browse_folder(self):
        folder = filedialog.askdirectory()
        if folder:
            self._add_files([folder])

    def _browse_output(self):
        folder = filedialog.askdirectory()
        if folder:
            self.output_var.set(folder)

    def _clear_queue(self):
        self.queued_files.clear()
        self._refresh_queue()

    def _remove_selected(self, event=None):
        for i in reversed(self.queue_lb.curselection()):
            del self.queued_files[i]
        self._refresh_queue()

    def _refresh_queue(self):
        self.queue_lb.delete(0, tk.END)
        for p in self.queued_files:
            self.queue_lb.insert(tk.END, f"  {Path(p).name}")
        self.queue_count.config(text=f"{len(self.queued_files)} clips")

    # ── Processing ────────────────────────────────────────────────────────────
    def _start(self):
        if not self.queued_files:
            messagebox.showwarning("No clips", "Add clips to the queue first.")
            return
        output_dir = self.output_var.get().strip()
        if not output_dir:
            messagebox.showwarning("No output", "Set an output folder.")
            return

        self.stop_event.clear()
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.prog_var.set(0)

        videos = list(self.queued_files)
        total = len(videos)

        def on_done(idx, total, clean, caps):
            pct = (idx / total) * 100
            self.log_queue.put(("progress", pct, f"{idx}/{total} clips done"))

        def on_complete(results):
            n_ok = sum(1 for r in results if r[0])
            self.log_queue.put(("done", n_ok, total))

        def run():
            run_queue(
                video_paths=videos,
                output_dir=output_dir,
                whisper_model_size=self.model_var.get(),
                silence_threshold=float(self.silence_thresh_var.get()),
                motion_threshold=float(self.motion_thresh_var.get()),
                log=lambda msg: self.log_queue.put(("log", msg)),
                caption_confidence=float(self.confidence_var.get()) / 100.0 if self.use_confidence.get() else 0.0,
                on_clip_done=on_done,
                on_complete=on_complete,
                stop_event=self.stop_event,
            )

        threading.Thread(target=run, daemon=True).start()

    def _stop(self):
        self.stop_event.set()
        self._log("⚠ Stop requested...", "warn")

    # ── Log ───────────────────────────────────────────────────────────────────
    def _log(self, msg, tag=""):
        if "✓" in msg:
            tag = "success"
        elif "✗" in msg or "error" in msg.lower():
            tag = "error"
        elif "⚠" in msg:
            tag = "warn"
        self.log_text.config(state="normal")
        self.log_text.insert(tk.END, msg + "\n", tag)
        self.log_text.config(state="disabled")
        self.log_text.see(tk.END)

    def _clear_log(self):
        self.log_text.config(state="normal")
        self.log_text.delete(1.0, tk.END)
        self.log_text.config(state="disabled")

    def _poll_log_queue(self):
        try:
            while True:
                item = self.log_queue.get_nowait()
                if item[0] == "log":
                    self._log(item[1])
                elif item[0] == "progress":
                    self.prog_var.set(item[1])
                    self.prog_label.config(text=item[2])
                elif item[0] == "done":
                    n_ok, total = item[1], item[2]
                    self.prog_var.set(100)
                    self.prog_label.config(text=f"Done: {n_ok}/{total}")
                    self.start_btn.config(state="normal")
                    self.stop_btn.config(state="disabled")
                    messagebox.showinfo("Done!",
                        f"{n_ok}/{total} clips processed\n"
                        f"{n_ok * 2} files saved\n\n"
                        f"Output: {self.output_var.get()}")
        except Exception:
            pass
        self.after(100, self._poll_log_queue)


if __name__ == "__main__":
    ClipProcessorApp().mainloop()
