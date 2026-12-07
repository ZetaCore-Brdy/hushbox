from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np

from audio_core.io import read_wav, write_wav


def deepfilternet_enhancer(
    chunk: np.ndarray,
    sample_rate: int,
    timeout_seconds: int = 120,
) -> np.ndarray:
    """Enhance a 48 kHz audio chunk using the standalone DeepFilterNet 3 binary."""
    if sample_rate != 48000:
        raise ValueError(f"DeepFilterNet 3 requires 48000 Hz audio, got {sample_rate} Hz")

    expected_samples = chunk.shape[0]
    if expected_samples == 0:
        return chunk

    with tempfile.TemporaryDirectory(prefix="dfnet_") as tmp:
        tmp_dir = Path(tmp)
        in_wav = tmp_dir / "chunk.wav"
        out_dir = tmp_dir / "out"
        out_dir.mkdir()

        write_wav(in_wav, chunk, sample_rate)
        res = subprocess.run(
            ["deep-filter", "--output-dir", str(out_dir), str(in_wav)],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        if res.returncode != 0:
            detail = (res.stderr or res.stdout or "").strip()
            raise RuntimeError(f"deep-filter failed: {detail}")

        enhanced, _ = read_wav(out_dir / in_wav.name)

    # Guard against STFT frame-boundary +/- few-sample length differences.
    if enhanced.shape[0] > expected_samples:
        enhanced = enhanced[:expected_samples]
    elif enhanced.shape[0] < expected_samples:
        pad = np.zeros((expected_samples - enhanced.shape[0], enhanced.shape[1]), dtype=np.float32)
        enhanced = np.concatenate([enhanced, pad], axis=0)

    return enhanced.astype(np.float32)
