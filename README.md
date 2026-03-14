# 🎮 TIKTOK/YOUTUBE SHORTS CLIPS
**Auto-edit gameplay clips → smart cuts + (kinda)zoom + captions**

Takes raw gameplay clips and outputs two polished versions:
- `clip_clean.mp4` — cut + zoomed, no captions
- `clip_captions.mp4` — cut + zoomed + TikTok-style word captions

---

## ✅ What It Does

1. **Removes boring parts** — detects silence + low motion together, cuts dead air
2. **Auto zoom** — punches in on hype words (kill, let's go, ace, etc.) and action moments
3. **Word captions** — Whisper AI transcribes your voice, renders word-by-word yellow highlights
4. **Bulk processing** — drop 10 clips, get 20 outputs while you sleep

---

## 🛠 Requirements

### 1. FFmpeg (mandatory)
```bash
# Windows
winget install ffmpeg

# Or with Chocolatey
choco install ffmpeg

# Mac
brew install ffmpeg

# Linux
sudo apt install ffmpeg
```

### 2. Python 3.10+
Download from https://python.org

### 3. Python packages
```bash
pip install -r requirements.txt
```

### 4. PyTorch with CUDA (for GPU acceleration)
Find your CUDA version: `nvidia-smi` (look for "CUDA Version" top right)

**CUDA 11.8:**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

**CUDA 12.1+:**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

---

## 🚀 Launch

```bash
cd clip_processor
python gui.py
```

---

## 🎛 Settings Guide

| Setting | What it does | Recommended |
|---|---|---|
| **Whisper Model** | AI accuracy vs speed | `base` (fast) or `small` (better) |
| **Silence Threshold** | How quiet = "silent" (dB) | `-35` |
| **Motion Threshold** | How still = "boring" | `8` for FPS, `5` for slower games |

---

## 📁 Output Structure

```
ClipOutput/
├── clip1_clean.mp4       ← no captions
├── clip1_captions.mp4    ← with captions
├── clip2_clean.mp4
├── clip2_captions.mp4
└── ...
```

---

## ⚡ Performance Tips

- Use Whisper `base` model for fastest processing
- GPU (CUDA) makes Whisper ~10x faster than CPU
- 3-minute clip at 1080p takes ~2-3 min on GPU
- Processing runs sequentially (one clip at a time) to avoid VRAM issues

---

## 🔧 Troubleshooting

**"ffmpeg not found"** → Make sure FFmpeg is installed and in PATH (restart terminal after install)

**"CUDA out of memory"** → Switch to `tiny` or `base` Whisper model

**Captions not showing** → Check that your mic audio is clear; Whisper needs audible speech

**Video has no cuts** → Lower the Motion Threshold slider (try 4-5 for slow scenes)

---

## 🗂 Project Structure

```
clip_processor/
├── gui.py              ← Launch this
├── processor.py        ← Batch orchestration
├── requirements.txt
├── pipeline/
│   ├── silence.py      ← Boring segment detection
│   ├── transcribe.py   ← Whisper transcription
│   ├── zoom.py         ← Auto zoom effects
│   ├── captions.py     ← Caption rendering
│   └── render.py       ← Final video export
├── input/              ← Optional: put clips here
└── output/             ← Outputs go here by default
```
