from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Callable

import numpy as np

from audio_core.chunking import Chunk, split_audio, stitch_chunks
from audio_core.io import (
    apply_ffmpeg_filter,
    canonicalize_with_ffmpeg,
    export_with_ffmpeg,
    probe_audio,
    read_wav,
    write_wav,
)
from audio_core.mastering import (
    limit_true_peak,
    master_audio,
    normalize_loudness,
    prelevel_input,
    remove_dc_offset,
)
from audio_core.profiles import get_profile

EnhancerFn = Callable[[np.ndarray, int], np.ndarray]
ProgressFn = Callable[[int, int], None]


def passthrough_enhancer(chunk: np.ndarray, sample_rate: int) -> np.ndarray:
    # shortcut: identity stub for local dev; swap for Modal GPU / Resemble Enhance client when deploying ML inference.
    del sample_rate
    return chunk


def enhance_buffer(
    audio: np.ndarray,
    sample_rate: int,
    enhancer: EnhancerFn = passthrough_enhancer,
    chunk_seconds: float = 45.0,
    overlap_seconds: float = 2.0,
    target_lufs: float = -16.0,
    ceiling_dbtp: float = -1.0,
    strength: float = 0.8,
    allow_wet_dry: bool = True,
    apply_mastering: bool = True,
    on_chunk_done: ProgressFn | None = None,
) -> np.ndarray:
    """Run in-memory DSP pipeline: DC clean -> pre-level -> chunk -> enhance -> OLA [-> wet/dry -> master]."""
    if not (0.0 <= strength <= 1.0):
        raise ValueError(f"strength must be in [0.0, 1.0], got {strength}")

    cleaned = prelevel_input(remove_dc_offset(audio), sample_rate=sample_rate)
    chunks = split_audio(
        cleaned,
        sample_rate=sample_rate,
        chunk_seconds=chunk_seconds,
        overlap_seconds=overlap_seconds,
    )
    if not chunks:
        return cleaned

    enhanced_chunks: list[Chunk] = []
    total = len(chunks)
    for chunk in chunks:
        processed = enhancer(chunk.audio, sample_rate)
        enhanced_chunks.append(
            Chunk(index=chunk.index, start=chunk.start, end=chunk.end, audio=processed)
        )
        if on_chunk_done is not None:
            on_chunk_done(chunk.index + 1, total)

    stitched = stitch_chunks(enhanced_chunks, total_samples=cleaned.shape[0])
    # Only wet/dry mix phase-aligned enhancers (e.g., DeepFilterNet); neural vocoders have independent phase.
    if allow_wet_dry and strength < 1.0:
        stitched = (strength * stitched + (1.0 - strength) * cleaned).astype(np.float32)

    if not apply_mastering:
        return stitched
    return master_audio(
        stitched,
        sample_rate=sample_rate,
        target_lufs=target_lufs,
        ceiling_dbtp=ceiling_dbtp,
    )


def enhance_file(
    src: Path,
    dst: Path,
    enhancer: EnhancerFn = passthrough_enhancer,
    profile: str = "podcast",
    sample_rate: int = 48000,
    channels: int = 1,
    chunk_seconds: float = 45.0,
    strength: float = 0.8,
    allow_wet_dry: bool = True,
    max_duration_seconds: float = 3600.0,
    on_chunk_done: ProgressFn | None = None,
) -> None:
    """Run end-to-end file pipeline: ffprobe -> canonicalize -> pre-level -> enhance -> profile EQ/comp -> master."""
    voice_profile = get_profile(profile)
    probe_audio(src, max_duration_seconds=max_duration_seconds)

    with tempfile.TemporaryDirectory(prefix="audio_cleanser_") as tmp:
        tmp_dir = Path(tmp)
        canonical_in = tmp_dir / "input.wav"
        stitched_wav = tmp_dir / "stitched.wav"
        shaped_wav = tmp_dir / "shaped.wav"
        mastered_out = tmp_dir / "output.wav"

        canonicalize_with_ffmpeg(src, canonical_in, sample_rate=sample_rate, channels=channels)
        audio, sr = read_wav(canonical_in)
        stitched = enhance_buffer(
            audio,
            sr,
            enhancer=enhancer,
            chunk_seconds=chunk_seconds,
            strength=strength,
            allow_wet_dry=allow_wet_dry,
            apply_mastering=False,
            on_chunk_done=on_chunk_done,
        )
        write_wav(stitched_wav, stitched, sr)

        # Apply profile EQ/compression, normalize to target LUFS, then catch isolated
        # plosive spikes with FFmpeg's lookahead limiter so spikes never drag down overall loudness.
        apply_ffmpeg_filter(stitched_wav, shaped_wav, voice_profile.ffmpeg_filter)
        shaped, sr = read_wav(shaped_wav)
        leveled = normalize_loudness(
            remove_dc_offset(shaped),
            sr,
            target_lufs=voice_profile.target_lufs,
        )
        leveled_wav = tmp_dir / "leveled.wav"
        limited_wav = tmp_dir / "limited.wav"
        write_wav(leveled_wav, leveled, sr)

        lim_lin = float(10.0 ** (voice_profile.ceiling_dbtp / 20.0))
        apply_ffmpeg_filter(
            leveled_wav,
            limited_wav,
            f"alimiter=limit={lim_lin:.4f}:attack=7:release=100:level=false:asc=true",
        )
        limited, sr = read_wav(limited_wav)
        mastered = limit_true_peak(limited, ceiling_dbtp=voice_profile.ceiling_dbtp)
        write_wav(mastered_out, mastered, sr)
        export_with_ffmpeg(mastered_out, dst)
