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


def compute_adaptive_eq(audio: np.ndarray, sample_rate: int) -> str:
    """Measure active speech spectral balance and return subtle corrective FFmpeg EQ filters."""
    arr = np.asarray(audio, dtype=np.float32)
    win = max(1, int(0.05 * sample_rate))
    if arr.shape[0] < win * 4:
        return ""

    mono = arr[:, 0] if arr.ndim == 2 else arr
    n_frames = mono.shape[0] // win
    frames = mono[: n_frames * win].reshape(n_frames, win)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    p50 = float(np.percentile(rms, 50))
    if p50 <= 1e-4:
        return ""

    speech = frames[rms >= p50].reshape(-1)
    # Cap FFT window to <= 262144 samples (~5.4s at 48kHz) so analysis stays instant (<15ms).
    if speech.shape[0] > 262144:
        step = speech.shape[0] // 262144
        speech = speech[::step]

    spec = np.abs(np.fft.rfft(speech)) ** 2
    freqs = np.fft.rfftfreq(speech.shape[0], d=1.0 / sample_rate)

    def _mean_psd_db(lo: float, hi: float) -> float:
        mask = (freqs >= lo) & (freqs < hi)
        if not np.any(mask):
            return -120.0
        return float(10.0 * np.log10(float(np.mean(spec[mask])) + 1e-20))

    low_mid = _mean_psd_db(150.0, 250.0)
    core_mid = _mean_psd_db(250.0, 1200.0)
    hi_pres = _mean_psd_db(2500.0, 6000.0)

    filters: list[str] = []

    # Trim small-room low-mid boominess or gently fill a thin mic.
    boom_delta = low_mid - core_mid
    if boom_delta > 4.0:
        cut_db = max(-3.0, -0.5 * (boom_delta - 4.0))
        filters.append(f"equalizer=f=195:t=q:w=1.2:g={cut_db:.1f}")
    elif boom_delta < -3.0:
        boost_db = min(2.0, 0.4 * (-3.0 - boom_delta))
        filters.append(f"equalizer=f=160:t=q:w=1.0:g={boost_db:.1f}")

    # Gently restore presence on dull/phone mics without boosting >8 kHz artifact grit.
    pres_delta = hi_pres - core_mid
    if pres_delta < -14.0:
        lift_db = min(2.5, 0.25 * (-14.0 - pres_delta))
        filters.append(f"equalizer=f=3600:t=q:w=1.0:g={lift_db:.1f}")
    elif pres_delta > -7.0:
        tame_db = max(-1.5, -0.3 * (pres_delta + 7.0))
        filters.append(f"equalizer=f=5200:t=q:w=1.2:g={tame_db:.1f}")

    return ",".join(filters)


def apply_subtle_warmth(
    audio: np.ndarray,
    drive: float = 0.25,
    mix: float = 0.2,
) -> np.ndarray:
    """Add gentle soft-saturation harmonic warmth without harsh clipping or aliasing."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0 or drive <= 0.0 or mix <= 0.0:
        return arr

    scale = 1.0 + drive
    sat = np.tanh(arr * scale) / np.tanh(scale)
    return ((1.0 - mix) * arr + mix * sat).astype(np.float32)


def add_studio_width(
    audio: np.ndarray,
    sample_rate: int,
    side_gain: float = 0.075,
) -> np.ndarray:
    """Expand mono speech into a subtle, 100% mono-compatible stereo studio soundstage.

    Uses Mid-Side early reflections (L = Mid + Side, R = Mid - Side) so summing L+R
    cancels Side identically with zero comb-filtering, while headphones gain natural space.
    """
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((0, 2), dtype=np.float32)

    mid = arr[:, 0] if arr.ndim == 2 else arr
    n = mid.shape[0]

    # Two short prime-spaced early reflections (11 ms and 19 ms) subtracted for decorrelated Side energy.
    d1 = max(1, int(round(0.011 * sample_rate)))
    d2 = max(1, int(round(0.019 * sample_rate)))
    side = np.zeros(n, dtype=np.float32)
    if d1 < n:
        side[d1:] += 0.65 * mid[:-d1]
    if d2 < n:
        side[d2:] -= 0.45 * mid[:-d2]

    # Band-limit Side to ~300 Hz - 6 kHz in frequency domain so bass stays dead-center mono
    # and high-frequency sibilance stays tight.
    spec = np.fft.rfft(side)
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    hp = 1.0 / (1.0 + (300.0 / np.maximum(freqs, 1.0)) ** 4)
    lp = 1.0 / (1.0 + (freqs / 6000.0) ** 4)
    side = np.fft.irfft(spec * (hp * lp), n=n).astype(np.float32)

    side *= side_gain
    left = mid + side
    right = mid - side
    return np.stack([left, right], axis=1).astype(np.float32)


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
