from __future__ import annotations

import numpy as np


def remove_dc_offset(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return arr
    return (arr - np.mean(arr, axis=0, keepdims=True)).astype(np.float32)


def prelevel_input(
    audio: np.ndarray,
    sample_rate: int,
    target_dbfs: float = -22.0,
    max_gain_db: float = 18.0,
    peak_ceiling: float = 0.85,
) -> np.ndarray:
    """Bring quiet recordings up into the ML model's sweet spot using active-frame RMS (pure NumPy)."""
    arr = np.asarray(audio, dtype=np.float32)
    win = max(1, int(0.05 * sample_rate))
    if arr.shape[0] < win:
        return arr

    n_frames = arr.shape[0] // win
    mono = arr[: n_frames * win, 0] if arr.ndim == 2 else arr[: n_frames * win]
    frame_rms = np.sqrt(np.mean(mono.reshape(n_frames, win) ** 2, axis=1))
    active = frame_rms[frame_rms >= np.percentile(frame_rms, 50)]
    rms = float(np.sqrt(np.mean(active**2))) if active.size else 0.0
    if rms <= 1e-4:  # < -80 dBFS: silence, leave untouched
        return arr

    cur_dbfs = 20.0 * np.log10(rms)
    if cur_dbfs >= target_dbfs:
        return arr

    gain_db = min(target_dbfs - cur_dbfs, max_gain_db)
    gain = float(10.0 ** (gain_db / 20.0))
    peak = float(np.max(np.abs(arr)))
    if peak * gain > peak_ceiling and peak > 0.0:
        gain = peak_ceiling / peak
    return (arr * gain).astype(np.float32)


def limit_peak(audio: np.ndarray, ceiling_db: float = -1.5) -> np.ndarray:
    """Soft-knee peak ceiling in pure NumPy (true-peak limiting runs in FFmpeg loudnorm + alimiter)."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return arr

    ceiling = float(10.0 ** (ceiling_db / 20.0))
    peak = float(np.max(np.abs(arr)))
    if peak <= ceiling or peak == 0.0:
        return arr

    scaled = arr * (ceiling / peak)
    knee = 0.96 * ceiling
    over = np.abs(scaled) > knee
    if np.any(over):
        headroom = ceiling - knee
        excess = np.abs(scaled[over]) - knee
        scaled[over] = np.sign(scaled[over]) * (knee + headroom * np.tanh(excess / headroom))
    return scaled.astype(np.float32)


def master_audio(
    audio: np.ndarray,
    sample_rate: int,
    target_dbfs: float = -18.0,
    ceiling_db: float = -1.5,
) -> np.ndarray:
    """Pure-NumPy fallback mastering for in-memory buffer tests (file pipeline uses 2-pass FFmpeg loudnorm)."""
    cleaned = remove_dc_offset(audio)
    leveled = prelevel_input(cleaned, sample_rate, target_dbfs=target_dbfs)
    return limit_peak(leveled, ceiling_db=ceiling_db)
