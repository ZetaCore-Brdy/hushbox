from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np

_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_AUDIO_STREAM_RE = re.compile(r"Stream\s+#\d+:\d+.*Audio:\s*([^,\s]+).*?,\s*(\d+)\s*Hz,\s*([^,]+)")
_LOUDNORM_JSON_RE = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.DOTALL)


def probe_audio(
    src: Path,
    max_duration_seconds: float = 3600.0,
    timeout_seconds: int = 30,
) -> dict[str, object]:
    """Validate media with ffmpeg (no ffprobe binary needed) and enforce duration limits."""
    cmd = ["ffmpeg", "-hide_banner", "-i", str(src)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_seconds)
    stderr = res.stderr or ""

    audio_match = _AUDIO_STREAM_RE.search(stderr)
    if not audio_match:
        lines = [ln.strip() for ln in stderr.splitlines() if ln.strip()]
        detail = lines[-1] if lines else "unreadable media"
        if "Invalid data" in stderr or "could not find codec" in stderr or "Error" in stderr:
            raise ValueError(f"Invalid media file: {detail}")
        raise ValueError(f"Invalid media file: {detail}")

    dur_match = _DURATION_RE.search(stderr)
    if not dur_match:
        raise ValueError("Could not determine audio duration")

    hours, mins, secs = dur_match.groups()
    duration = int(hours) * 3600 + int(mins) * 60 + float(secs)
    if duration <= 0:
        raise ValueError("Audio duration must be greater than 0s")
    if duration > max_duration_seconds:
        raise ValueError(
            f"Audio duration ({duration:.1f}s) exceeds limit ({max_duration_seconds:.0f}s)"
        )

    ch_desc = audio_match.group(3).strip().lower()
    channels = 1 if "mono" in ch_desc else (2 if "stereo" in ch_desc else 0)
    return {
        "duration": duration,
        "codec": audio_match.group(1),
        "sample_rate": int(audio_match.group(2)),
        "channels": channels,
    }


def canonicalize_with_ffmpeg(
    src: Path,
    dst: Path,
    sample_rate: int = 48000,
    channels: int = 1,
    highpass_hz: float | None = 80.0,
    timeout_seconds: int = 300,
) -> None:
    """Decode arbitrary input media to canonical 48 kHz 32-bit float WAV."""
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn"]
    if highpass_hz:
        cmd.extend(["-af", f"highpass=f={highpass_hz}:poles=2"])
    cmd.extend(["-ac", str(channels), "-ar", str(sample_rate), "-c:a", "pcm_f32le", str(dst)])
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


def loudnorm_2pass_with_ffmpeg(
    src: Path,
    dst: Path,
    target_lufs: float = -18.0,
    true_peak_dbtp: float = -1.5,
    target_lra: float = 7.0,
    timeout_seconds: int = 300,
) -> None:
    """Normalize loudness and true peak via FFmpeg's ITU-R BS.1770 2-pass loudnorm (32-bit float)."""
    pass1 = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-i",
            str(src),
            "-af",
            f"loudnorm=I={target_lufs}:TP={true_peak_dbtp}:LRA={target_lra}:print_format=json",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
    )
    match = _LOUDNORM_JSON_RE.search(pass1.stderr or "")
    if not match:
        # Fallback to single-pass copy if input is too short/silent for BS.1770 gating.
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-c:a", "pcm_f32le", str(dst)],
            check=True,
            capture_output=True,
            timeout=timeout_seconds,
        )
        return

    stats = json.loads(match.group(0))
    input_i = stats.get("input_i", "-inf")
    if input_i in ("-inf", "inf", "nan") or float(input_i) < -70.0:
        # Leave silence untouched instead of amplifying noise floor.
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-c:a", "pcm_f32le", str(dst)],
            check=True,
            capture_output=True,
            timeout=timeout_seconds,
        )
        return

    # Pass 2: linear EBU R128 loudnorm + smooth lookahead true-peak limiter.
    lim_lin = float(10.0 ** (true_peak_dbtp / 20.0))
    af = (
        f"loudnorm=I={target_lufs}:TP={true_peak_dbtp}:LRA={target_lra}:linear=true:"
        f"measured_I={stats['input_i']}:measured_LRA={stats['input_lra']}:"
        f"measured_TP={stats['input_tp']}:measured_thresh={stats['input_thresh']}:"
        f"offset={stats['target_offset']},"
        f"alimiter=limit={lim_lin:.4f}:attack=7:release=100:level=false:asc=true"
    )
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-af", af, "-ar", "48000", "-c:a", "pcm_f32le", str(dst)],
        check=True,
        capture_output=True,
        timeout=timeout_seconds,
    )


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
