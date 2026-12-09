# Audio Cleanser

Zero-dependency local speech cleanser powered by **DeepFilterNet 3** and **FFmpeg** (2-pass EBU R128 `-16 LUFS` broadcast mastering). Runs 100% offline using Python's standard library — no Docker, no `.venv`, no `pip install`.

## Quick Start (Windows)

```powershell
.\start
```

Then open **http://127.0.0.1:8000** and drop any `.wav`, `.mp3`, `.m4a`, `.flac`, or `.ogg` file.

On first run, `start.bat` automatically runs `scripts/setup_local.ps1` to download `deep-filter.exe` (~25.7 MB) and `ffmpeg.exe` (only if `ffmpeg` is not already on PATH) into `.local/bin/`.

## Signal Chain

1. **Pre-clean:** 80 Hz high-pass filter, 48 kHz mono canonicalization
2. **Denoise:** DeepFilterNet 3 (`-D --pf --pf-beta 0.025`, attenuation controlled by the Strength slider)
3. **Broadcast Mastering:** Subtle chest warmth, 280 Hz room-mud cut, 3.2 kHz presence, 6.8 kHz de-ess, 11 kHz air, smooth compression, soft-clip warmth
4. **Loudness:** 2-pass EBU R128 `loudnorm` (`-16 LUFS`, `-1.5 dBTP`)
