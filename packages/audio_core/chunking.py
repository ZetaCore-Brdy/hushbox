from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Chunk:
    index: int
    start: int
    end: int
    audio: np.ndarray  # float32, shape (samples, channels)


def _as_2d_float32(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return arr[:, np.newaxis]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")
    return arr


def split_audio(
    audio: np.ndarray,
    sample_rate: int,
    chunk_seconds: float = 15.0,
    overlap_seconds: float = 2.0,
) -> list[Chunk]:
    """Split audio into deterministic overlapping chunks without padding."""
    arr = _as_2d_float32(audio)
    total_samples = arr.shape[0]
    if total_samples == 0:
        return []

    chunk_samples = int(round(chunk_seconds * sample_rate))
    overlap_samples = int(round(overlap_seconds * sample_rate))
    if chunk_samples <= 0:
        raise ValueError("chunk_seconds must produce at least 1 sample")
    if not (0 <= overlap_samples < chunk_samples):
        raise ValueError("overlap_seconds must be >= 0 and < chunk_seconds")

    if total_samples <= chunk_samples:
        return [Chunk(index=0, start=0, end=total_samples, audio=arr.copy())]

    hop = chunk_samples - overlap_samples
    chunks: list[Chunk] = []
    start = 0
    idx = 0
    while start < total_samples:
        end = min(start + chunk_samples, total_samples)
        chunks.append(Chunk(index=idx, start=start, end=end, audio=arr[start:end].copy()))
        if end == total_samples:
            break
        start += hop
        idx += 1
    return chunks


def stitch_chunks(chunks: list[Chunk], total_samples: int) -> np.ndarray:
    """Reassemble overlapping chunks with raised-cosine overlap-add crossfades."""
    if total_samples == 0 or not chunks:
        return np.zeros((total_samples, 1), dtype=np.float32)

    ordered = sorted(chunks, key=lambda c: c.index)
    channels = _as_2d_float32(ordered[0].audio).shape[1]
    out = np.zeros((total_samples, channels), dtype=np.float32)
    weights = np.zeros((total_samples, 1), dtype=np.float32)

    for i, chunk in enumerate(ordered):
        buf = _as_2d_float32(chunk.audio)
        expected = chunk.end - chunk.start
        if buf.shape[0] != expected:
            raise ValueError(
                f"Chunk {chunk.index} sample count drift: expected {expected}, got {buf.shape[0]}"
            )

        w = np.ones((expected, 1), dtype=np.float32)

        if i > 0:
            fade_in = min(ordered[i - 1].end - chunk.start, expected)
            if fade_in > 0:
                # Midpoint sampling keeps fade_in + fade_out == 1.0 at every overlap sample.
                t = (np.arange(fade_in, dtype=np.float32) + 0.5) / fade_in
                w[:fade_in, 0] *= 0.5 * (1.0 - np.cos(np.pi * t))

        if i < len(ordered) - 1:
            fade_out = min(chunk.end - ordered[i + 1].start, expected)
            if fade_out > 0:
                t = (np.arange(fade_out, dtype=np.float32) + 0.5) / fade_out
                w[-fade_out:, 0] *= 0.5 * (1.0 + np.cos(np.pi * t))

        out[chunk.start : chunk.end] += buf * w
        weights[chunk.start : chunk.end] += w

    return out / np.maximum(weights, 1e-8)
