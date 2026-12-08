from __future__ import annotations

from fractions import Fraction
import subprocess
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from audio_core.io import read_wav, write_wav


def deepfilternet_enhancer(
    chunk: np.ndarray,
    sample_rate: int,
    atten_lim_db: float = 100.0,
    pf_beta: float = 0.025,
    timeout_seconds: int = 120,
) -> np.ndarray:
    """Enhance a 48 kHz audio chunk using the standalone DeepFilterNet 3 binary."""
    if sample_rate != 48000:
        raise ValueError(f"DeepFilterNet 3 requires 48000 Hz audio, got {sample_rate} Hz")

    expected_samples = chunk.shape[0]
    if expected_samples == 0:
        return chunk

    # Pad 50ms of tail silence so `deep-filter -D` (30ms lookahead compensation)
    # never truncates the real audio tail.
    tail_pad = np.zeros((2400, chunk.shape[1]), dtype=np.float32)
    padded = np.concatenate([chunk, tail_pad], axis=0)

    with tempfile.TemporaryDirectory(prefix="dfnet_") as tmp:
        tmp_dir = Path(tmp)
        in_wav = tmp_dir / "chunk.wav"
        out_dir = tmp_dir / "out"
        out_dir.mkdir()

        write_wav(in_wav, padded, sample_rate)
        res = subprocess.run(
            [
                "deep-filter",
                "-D",
                "--pf",
                "--pf-beta",
                f"{pf_beta:.3f}",
                "-a",
                f"{atten_lim_db:.1f}",
                "--min-db-thresh=-20",
                "--output-dir",
                str(out_dir),
                str(in_wav),
            ],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        if res.returncode != 0:
            detail = (res.stderr or res.stdout or "").strip()
            raise RuntimeError(f"deep-filter failed: {detail}")

        enhanced, _ = read_wav(out_dir / in_wav.name)

    if enhanced.shape[0] > expected_samples:
        enhanced = enhanced[:expected_samples]
    elif enhanced.shape[0] < expected_samples:
        pad = np.zeros((expected_samples - enhanced.shape[0], enhanced.shape[1]), dtype=np.float32)
        enhanced = np.concatenate([enhanced, pad], axis=0)

    return enhanced.astype(np.float32)


def remote_gpu_enhancer(
    chunk: np.ndarray,
    sample_rate: int,
    endpoint_url: str,
    timeout_seconds: int = 300,
) -> np.ndarray:
    """Send a WAV chunk to an external serverless GPU endpoint (e.g., Modal Resemble Enhance)."""
    if not endpoint_url:
        raise RuntimeError("GPU_ENHANCE_URL is not configured")

    expected_samples = chunk.shape[0]
    if expected_samples == 0:
        return chunk

    with tempfile.TemporaryDirectory(prefix="remote_gpu_") as tmp:
        tmp_dir = Path(tmp)
        in_wav = tmp_dir / "in.wav"
        out_wav = tmp_dir / "out.wav"
        write_wav(in_wav, chunk, sample_rate)

        req = urllib.request.Request(
            endpoint_url,
            data=in_wav.read_bytes(),
            headers={"Content-Type": "audio/wav"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            out_wav.write_bytes(resp.read())

        enhanced, out_sr = read_wav(out_wav)

    if out_sr != sample_rate:
        ratio = Fraction(sample_rate, int(out_sr)).limit_denominator(1000)
        enhanced = resample_poly(enhanced, ratio.numerator, ratio.denominator, axis=0).astype(
            np.float32
        )

    if enhanced.shape[0] > expected_samples:
        enhanced = enhanced[:expected_samples]
    elif enhanced.shape[0] < expected_samples:
        pad = np.zeros((expected_samples - enhanced.shape[0], enhanced.shape[1]), dtype=np.float32)
        enhanced = np.concatenate([enhanced, pad], axis=0)

    return enhanced.astype(np.float32)
