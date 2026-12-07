from __future__ import annotations

import numpy as np
from scipy.signal import resample_poly


def remove_dc_offset(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return arr
    return (arr - np.mean(arr, axis=0, keepdims=True)).astype(np.float32)


def normalize_loudness(
    audio: np.ndarray,
    sample_rate: int,
    target_lufs: float = -16.0,
    silence_floor_lufs: float = -70.0,
) -> np.ndarray:
    """Normalize integrated loudness to EBU R128 / ITU-R BS.1770 target LUFS."""
    import pyloudnorm as pyln

    arr = np.asarray(audio, dtype=np.float32)
    # BS.1770 requires at least one 400ms gating block.
    if arr.shape[0] < int(0.4 * sample_rate):
        return arr

    meter = pyln.Meter(sample_rate)
    loudness = float(meter.integrated_loudness(arr))
    if not np.isfinite(loudness) or loudness < silence_floor_lufs:
        return arr

    gain = float(10.0 ** ((target_lufs - loudness) / 20.0))
    return (arr * gain).astype(np.float32)


def measure_true_peak(audio: np.ndarray, oversample: int = 4) -> float:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return 0.0
    upsampled = resample_poly(arr, oversample, 1, axis=0)
    return float(np.max(np.abs(upsampled)))


def limit_true_peak(
    audio: np.ndarray,
    ceiling_dbtp: float = -1.0,
    oversample: int = 4,
) -> np.ndarray:
    """Ensure 4x-oversampled true peak stays at or below ceiling_dbtp."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return arr

    ceiling = float(10.0 ** (ceiling_dbtp / 20.0))
    peak = measure_true_peak(arr, oversample=oversample)
    if peak <= ceiling or peak == 0.0:
        return arr

    # shortcut: uniform peak scaling + hard ceiling clip; upgrade to lookahead brickwall limiter if preserving loudness on spiky transients matters.
    scaled = arr * (ceiling / peak)
    return np.clip(scaled, -ceiling, ceiling).astype(np.float32)


def master_audio(
    audio: np.ndarray,
    sample_rate: int,
    target_lufs: float = -16.0,
    ceiling_dbtp: float = -1.0,
) -> np.ndarray:
    cleaned = remove_dc_offset(audio)
    leveled = normalize_loudness(cleaned, sample_rate, target_lufs=target_lufs)
    return limit_true_peak(leveled, ceiling_dbtp=ceiling_dbtp)
