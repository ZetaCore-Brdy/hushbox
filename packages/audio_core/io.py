from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np


def probe_audio(
    src: Path,
    max_duration_seconds: float = 3600.0,
    timeout_seconds: int = 30,
) -> dict[str, object]:
    """Validate media with ffprobe and enforce audio stream + duration limits."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(src),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_seconds)
    if res.returncode != 0:
        detail = (res.stderr or "").strip().splitlines()[-1:] or ["unreadable media"]
        raise ValueError(f"Invalid media file: {detail[0]}")

    data = json.loads(res.stdout or "{}")
    audio_streams = [s for s in data.get("streams", []) if s.get("codec_type") == "audio"]
    if not audio_streams:
        raise ValueError("File contains no audio stream")

    stream = audio_streams[0]
    raw_duration = stream.get("duration") or data.get("format", {}).get("duration")
    try:
        duration = float(raw_duration)
    except (TypeError, ValueError) as exc:
        raise ValueError("Could not determine audio duration") from exc

    if duration <= 0:
        raise ValueError("Audio duration must be greater than 0s")
    if duration > max_duration_seconds:
        raise ValueError(
            f"Audio duration ({duration:.1f}s) exceeds limit ({max_duration_seconds:.0f}s)"
        )

    return {
        "duration": duration,
        "codec": stream.get("codec_name", "unknown"),
        "sample_rate": int(stream.get("sample_rate") or 0),
        "channels": int(stream.get("channels") or 0),
    }


def canonicalize_with_ffmpeg(
    src: Path,
    dst: Path,
    sample_rate: int = 48000,
    channels: int = 1,
    timeout_seconds: int = 300,
) -> None:
    """Decode arbitrary input media to canonical 48 kHz 32-bit float WAV with 80 Hz rumble cut."""
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(src),
        "-vn",
        "-af",
        "highpass=f=80:poles=2",
        "-ac",
        str(channels),
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_f32le",
        str(dst),
    ]
    subprocess.run(cmd, check=True, capture_output=True, timeout=timeout_seconds)


def apply_ffmpeg_filter(
    src: Path,
    dst: Path,
    audio_filter: str,
    timeout_seconds: int = 300,
) -> None:
    """Apply an FFmpeg audio filter graph while preserving 32-bit float WAV."""
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(src),
        "-af",
        audio_filter,
        "-c:a",
        "pcm_f32le",
        str(dst),
    ]
    subprocess.run(cmd, check=True, capture_output=True, timeout=timeout_seconds)


def export_with_ffmpeg(
    src: Path,
    dst: Path,
    bitrate: str = "192k",
    timeout_seconds: int = 300,
) -> None:
    """Encode mastered WAV to target output format inferred from dst suffix."""
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src)]
    if dst.suffix.lower() in {".mp3", ".m4a", ".aac", ".ogg"}:
        cmd.extend(["-b:a", bitrate])
    cmd.append(str(dst))
    subprocess.run(cmd, check=True, capture_output=True, timeout=timeout_seconds)


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return data, int(sr)


def write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    import soundfile as sf

    sf.write(str(path), audio, sample_rate, subtype="FLOAT")
