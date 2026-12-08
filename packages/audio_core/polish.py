from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt, spectrogram, welch


def measure_ebur128(wav_path: Path) -> dict[str, float]:
    """Measure integrated LUFS, LRA (LU), and true peak (dBTP) via FFmpeg ebur128."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-i",
        str(wav_path),
        "-af",
        "ebur128=peak=true",
        "-f",
        "null",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    text = res.stderr
    summary = text.split("Summary:")[-1] if "Summary:" in text else text

    def _grab(pattern: str) -> float:
        m = re.search(pattern, summary)
        return float(m.group(1)) if m else float("nan")

    return {
        "lufs": _grab(r"I:\s+(-?\d+(?:\.\d+)?)\s+LUFS"),
        "lra": _grab(r"LRA:\s+(\d+(?:\.\d+)?)\s+LU"),
        "true_peak_dbtp": _grab(r"Peak:\s+(-?\d+(?:\.\d+)?)\s+dBFS"),
    }


def measure_audio(wav_path: Path) -> dict[str, object]:
    """Measure loudness, true peak, gap noise floor, spectral balance, and resonances."""
    info = sf.info(str(wav_path))
    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    mono = audio[:, 0]

    ebur = measure_ebur128(wav_path)
    # Also compute 4x oversampled true peak directly in float32.
    tp_lin = float(np.max(np.abs(resample_poly(audio, 4, 1, axis=0))))
    tp_db = float(20.0 * np.log10(tp_lin + 1e-12))

    # 50 ms RMS frames to separate speech frames from inter-phrase gaps.
    win = max(1, int(0.05 * sr))
    n_frames = len(mono) // win
    frames = mono[: n_frames * win].reshape(n_frames, win)
    frame_rms_db = 20.0 * np.log10(np.sqrt(np.mean(frames**2, axis=1)) + 1e-12)

    p90 = float(np.percentile(frame_rms_db, 90))
    gap_mask = frame_rms_db < (p90 - 25.0)
    speech_mask = frame_rms_db >= (p90 - 15.0)

    gap_floor_db = (
        float(np.median(frame_rms_db[gap_mask]))
        if np.any(gap_mask)
        else float(np.percentile(frame_rms_db, 10))
    )

    speech_audio = (
        frames[speech_mask].reshape(-1) if np.any(speech_mask) else mono
    )
    freqs, psd = welch(speech_audio, fs=sr, nperseg=min(4096, len(speech_audio)))

    def _band_db(f_lo: float, f_hi: float) -> float:
        mask = (freqs >= f_lo) & (freqs < f_hi)
        if not np.any(mask):
            return float("nan")
        # Integrated band power (dB) so bandwidth comparisons match perceptual energy.
        df = freqs[1] - freqs[0]
        power = float(np.sum(psd[mask]) * df)
        return float(10.0 * np.log10(power + 1e-20))

    b_80_200 = _band_db(80, 200)
    b_150_250 = _band_db(150, 250)
    b_250_1k = _band_db(250, 1000)
    b_100_4k = _band_db(100, 4000)
    b_4k_8k = _band_db(4000, 8000)
    b_8k_16k = _band_db(8000, 16000)
    b_16k_22k = _band_db(16000, min(22000, sr / 2))

    # Detect narrowband resonances in 2-15 kHz (> 8 dB prominence over local median).
    hi_mask = (freqs >= 2000) & (freqs <= 15000)
    hi_freqs = freqs[hi_mask]
    hi_db = 10.0 * np.log10(psd[hi_mask] + 1e-20)
    resonances: list[dict[str, float]] = []
    if len(hi_db) > 40:
        half_w = 15
        for idx in range(half_w, len(hi_db) - half_w):
            local_med = float(np.median(hi_db[idx - half_w : idx + half_w + 1]))
            prom = float(hi_db[idx] - local_med)
            if prom > 8.0 and hi_db[idx] == np.max(hi_db[idx - 5 : idx + 6]):
                resonances.append({"freq_hz": round(float(hi_freqs[idx]), 1), "prominence_db": round(prom, 2)})

    return {
        "sample_rate": int(sr),
        "channels": int(info.channels),
        "subtype": info.subtype,
        "duration_s": round(float(info.duration), 3),
        "lufs": round(ebur["lufs"], 2),
        "lra_lu": round(ebur["lra"], 2),
        "true_peak_dbtp": round(max(ebur["true_peak_dbtp"], tp_db), 2),
        "gap_floor_dbfs": round(gap_floor_db, 1),
        "gap_frame_pct": round(100.0 * float(np.mean(gap_mask)), 1),
        "band_db": {
            "80_200": round(b_80_200, 1),
            "150_250": round(b_150_250, 1),
            "250_1000": round(b_250_1k, 1),
            "100_4000": round(b_100_4k, 1),
            "4000_8000": round(b_4k_8k, 1),
            "8000_16000": round(b_8k_16k, 1),
            "16000_22000": round(b_16k_22k, 1),
        },
        "ratio_4k_8k_vs_01_4k_db": round(b_4k_8k - b_100_4k, 1),
        "ratio_150_250_vs_250_1k_db": round(b_150_250 - b_250_1k, 1),
        "resonances_2k_15k": resonances[:5],
    }


def generate_room_tone(
    n_samples: int,
    sample_rate: int,
    channels: int,
    target_dbfs: float = -56.5,
    seed: int = 42,
) -> np.ndarray:
    """Synthesize plausible low-level pink-tilted room tone (~60 Hz - 4 kHz) in float32."""
    rng = np.random.default_rng(seed)
    white = rng.standard_normal((n_samples, channels)).astype(np.float64)

    # 1/f pink tilt in frequency domain + gentle room band-limiting (60 Hz HP, 4 kHz LP).
    spec = np.fft.rfft(white, axis=0)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate)
    pink_weight = np.where(freqs > 0, 1.0 / np.sqrt(np.maximum(freqs, 20.0)), 0.0)
    pink = np.fft.irfft(spec * pink_weight[:, np.newaxis], n=n_samples, axis=0)

    sos_hp = butter(2, 60.0, btype="highpass", fs=sample_rate, output="sos")
    sos_lp = butter(2, 4000.0, btype="lowpass", fs=sample_rate, output="sos")
    shaped = sosfilt(sos_lp, sosfilt(sos_hp, pink, axis=0), axis=0)

    rms = float(np.sqrt(np.mean(shaped**2)) + 1e-12)
    target_rms = float(10.0 ** (target_dbfs / 20.0))
    return (shaped * (target_rms / rms)).astype(np.float32)


def polish_wav(
    src_wav: Path,
    dst_wav: Path,
    spectrogram_png: Path | None = None,
    *,
    room_tone_dbfs: float = -56.5,
    lowpass_hz: float = 16000.0,
    highpass_hz: float = 70.0,
    high_shelf_db: float = 1.5,
    high_shelf_hz: float = 6000.0,
    boom_cut_db: float = -2.0,
    boom_cut_hz: float = 190.0,
    target_lufs: float = -16.0,
    true_peak_dbtp: float = -1.5,
    lead_in_s: float = 0.3,
    tail_s: float = 0.5,
) -> dict[str, object]:
    """Apply subtle 32-bit float post-mastering polish without re-denoising, export 16-bit WAV."""
    import pyloudnorm as pyln

    before = measure_audio(src_wav)
    audio, sr = sf.read(str(src_wav), dtype="float32", always_2d=True)
    channels = audio.shape[1]

    # Step 2b + 2c + 2d (EQ + gentle 2:1 compression + 16 kHz LP) in 32-bit float.
    filters = [
        f"highpass=f={highpass_hz}:poles=2",
    ]
    if boom_cut_db < 0.0:
        filters.append(f"equalizer=f={boom_cut_hz}:t=q:w=1.2:g={boom_cut_db}")
    if high_shelf_db != 0.0:
        filters.append(f"treble=g={high_shelf_db}:f={high_shelf_hz}:t=q:w=0.7")
    filters.append(f"lowpass=f={lowpass_hz}:poles=2")
    filters.append("acompressor=threshold=-22dB:ratio=2.0:attack=15:release=180:makeup=1.0")
    filter_chain = ",".join(filters)

    with tempfile.TemporaryDirectory(prefix="polish_") as tmp:
        tmp_dir = Path(tmp)
        f_in = tmp_dir / "in_f32.wav"
        f_eq = tmp_dir / "eq_comp_f32.wav"
        f_norm = tmp_dir / "norm_room_f32.wav"
        f_lim = tmp_dir / "lim_f32.wav"

        sf.write(str(f_in), audio, sr, subtype="FLOAT")
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(f_in), "-af", filter_chain, "-c:a", "pcm_f32le", str(f_eq)],
            check=True,
            capture_output=True,
        )

        # Exact integrated LUFS normalization in 32-bit float.
        eq_audio, _ = sf.read(str(f_eq), dtype="float32", always_2d=True)
        meter = pyln.Meter(sr)
        cur_lufs = float(meter.integrated_loudness(eq_audio))
        gain_db = target_lufs - cur_lufs if np.isfinite(cur_lufs) else 0.0
        leveled = (eq_audio * float(10.0 ** (gain_db / 20.0))).astype(np.float32)

        # Step 2a + 2e: Pad 0.3s lead-in & 0.5s tail and layer exact -56.5 dBFS room tone
        # AFTER LUFS gain so compressor/makeup gain cannot pull the noise floor above target.
        lead_n = int(round(lead_in_s * sr))
        tail_n = int(round(tail_s * sr))
        total_n = lead_n + leveled.shape[0] + tail_n

        edge_n = min(int(0.015 * sr), leveled.shape[0] // 4)
        if edge_n > 0:
            fade = np.linspace(0.0, 1.0, edge_n, dtype=np.float32)[:, np.newaxis]
            leveled[:edge_n] *= fade
            leveled[-edge_n:] *= fade[::-1]

        padded = np.zeros((total_n, channels), dtype=np.float32)
        padded[lead_n : lead_n + leveled.shape[0]] = leveled

        room = generate_room_tone(total_n, sr, channels, target_dbfs=room_tone_dbfs)
        room_fade_n = min(int(0.025 * sr), total_n // 8)
        if room_fade_n > 0:
            rf = np.linspace(0.0, 1.0, room_fade_n, dtype=np.float32)[:, np.newaxis]
            room[:room_fade_n] *= rf
            room[-room_fade_n:] *= rf[::-1]

        with_room = (padded + room).astype(np.float32)
        sf.write(str(f_norm), with_room, sr, subtype="FLOAT")

        lim_lin = float(10.0 ** (true_peak_dbtp / 20.0))
        # FFmpeg alimiter with asc=true + level=false preserves LUFS while holding <= -1.5 dBTP.
        lim_filter = f"alimiter=limit={lim_lin:.4f}:attack=5:release=60:level=false:asc=true"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(f_norm), "-af", lim_filter, "-c:a", "pcm_f32le", str(f_lim)],
            check=True,
            capture_output=True,
        )

        # Final true-peak safety check at 4x oversampling in float32 before 16-bit PCM export.
        final_f32, _ = sf.read(str(f_lim), dtype="float32", always_2d=True)
        tp_lin = float(np.max(np.abs(resample_poly(final_f32, 4, 1, axis=0))))
        if tp_lin > lim_lin and tp_lin > 0.0:
            final_f32 = (final_f32 * (lim_lin / tp_lin)).astype(np.float32)

        dst_wav.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dst_wav), final_f32, sr, subtype="PCM_16")

    after = measure_audio(dst_wav)

    if spectrogram_png is not None:
        _save_spectrogram_comparison(src_wav, dst_wav, spectrogram_png, before, after)

    return {
        "before": before,
        "after": after,
        "params": {
            "room_tone_dbfs": room_tone_dbfs,
            "lead_in_s": lead_in_s,
            "tail_s": tail_s,
            "ffmpeg_eq_comp": filter_chain,
            "lufs_gain_applied_db": round(gain_db, 2),
            "ffmpeg_limiter": lim_filter,
            "target_lufs": target_lufs,
            "true_peak_ceiling_dbtp": true_peak_dbtp,
        },
    }


def _save_spectrogram_comparison(
    before_wav: Path,
    after_wav: Path,
    out_png: Path,
    before_stats: dict[str, object],
    after_stats: dict[str, object],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y1, sr1 = sf.read(str(before_wav), dtype="float32", always_2d=True)
    y2, sr2 = sf.read(str(after_wav), dtype="float32", always_2d=True)

    f1, t1, s1 = spectrogram(y1[:, 0], fs=sr1, nperseg=1024, noverlap=768)
    f2, t2, s2 = spectrogram(y2[:, 0], fs=sr2, nperseg=1024, noverlap=768)

    fig, axes = plt.subplots(2, 1, figsize=(12, 7.5), sharex=False, sharey=True)
    vmin, vmax = -110, -20

    im1 = axes[0].pcolormesh(t1, f1 / 1000.0, 10 * np.log10(s1 + 1e-12), shading="gouraud", vmin=vmin, vmax=vmax, cmap="magma")
    axes[0].set_title(
        f"Before  |  {before_stats['lufs']} LUFS, {before_stats['true_peak_dbtp']} dBTP, "
        f"gap floor {before_stats['gap_floor_dbfs']} dBFS, 4-8k/0.1-4k {before_stats['ratio_4k_8k_vs_01_4k_db']} dB"
    )
    axes[0].set_ylabel("Frequency (kHz)")
    axes[0].set_ylim(0, 22)
    axes[0].axhline(16.0, color="cyan", linestyle="--", linewidth=0.8, alpha=0.6)

    axes[1].pcolormesh(t2, f2 / 1000.0, 10 * np.log10(s2 + 1e-12), shading="gouraud", vmin=vmin, vmax=vmax, cmap="magma")
    axes[1].set_title(
        f"After  |  {after_stats['lufs']} LUFS, {after_stats['true_peak_dbtp']} dBTP, "
        f"gap floor {after_stats['gap_floor_dbfs']} dBFS, 4-8k/0.1-4k {after_stats['ratio_4k_8k_vs_01_4k_db']} dB"
    )
    axes[1].set_ylabel("Frequency (kHz)")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylim(0, 22)
    axes[1].axhline(16.0, color="cyan", linestyle="--", linewidth=0.8, alpha=0.6)

    fig.subplots_adjust(right=0.90, hspace=0.32)
    cbar_ax = fig.add_axes([0.92, 0.12, 0.018, 0.76])
    cbar = fig.colorbar(im1, cax=cbar_ax)
    cbar.set_label("Power (dB)")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_wav", type=Path)
    parser.add_argument("--measure-only", action="store_true")
    parser.add_argument("--out-wav", type=Path)
    parser.add_argument("--out-png", type=Path)
    parser.add_argument("--room-tone-dbfs", type=float, default=-56.5)
    parser.add_argument("--high-shelf-db", type=float, default=1.5)
    parser.add_argument("--boom-cut-db", type=float, default=-2.0)
    parser.add_argument("--target-lufs", type=float, default=-16.0)
    parser.add_argument("--true-peak-dbtp", type=float, default=-1.5)
    args = parser.parse_args()

    if args.measure_only:
        print(json.dumps(measure_audio(args.input_wav), indent=2))
        return

    result = polish_wav(
        args.input_wav,
        args.out_wav,
        args.out_png,
        room_tone_dbfs=args.room_tone_dbfs,
        high_shelf_db=args.high_shelf_db,
        boom_cut_db=args.boom_cut_db,
        target_lufs=args.target_lufs,
        true_peak_dbtp=args.true_peak_dbtp,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
