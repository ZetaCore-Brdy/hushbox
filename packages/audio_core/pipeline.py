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
    loudnorm_2pass_with_ffmpeg,
    probe_audio,
    read_wav,
    write_wav,
)
from audio_core.mastering import (
    add_studio_width,
    apply_subtle_warmth,
    compute_adaptive_eq,
    master_audio,
    prelevel_input,
    remove_dc_offset,
)
from audio_core.profiles import get_profile

EnhancerFn = Callable[[np.ndarray, int], np.ndarray]
ProgressFn = Callable[[int, int], None]


def passthrough_enhancer(chunk: np.ndarray, sample_rate: int) -> np.ndarray:
    # shortcut: identity stub for tests; production uses DeepFilterNet 3 or a remote GPU enhancer.
    del sample_rate
    return chunk


def enhance_buffer(
    audio: np.ndarray,
    sample_rate: int,
    enhancer: EnhancerFn = passthrough_enhancer,
    chunk_seconds: float = 45.0,
    overlap_seconds: float = 2.0,
    target_dbfs: float = -18.0,
    ceiling_db: float = -1.5,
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
    if allow_wet_dry and strength < 1.0:
        stitched = (strength * stitched + (1.0 - strength) * cleaned).astype(np.float32)

    if not apply_mastering:
        return stitched
    return master_audio(
        stitched,
        sample_rate=sample_rate,
        target_dbfs=target_dbfs,
        ceiling_db=ceiling_db,
    )


def enhance_file(
    src: Path,
    dst: Path,
    enhancer: EnhancerFn = passthrough_enhancer,
    profile: str = "podcast",
    sample_rate: int = 48000,
    channels: int = 1,
    chunk_seconds: float = 45.0,
    strength: float = 1.0,
    allow_wet_dry: bool = False,
    max_duration_seconds: float = 3600.0,
    on_chunk_done: ProgressFn | None = None,
) -> None:
    """Run end-to-end file pipeline: ffmpeg probe -> canonicalize -> enhance -> profile EQ/comp -> 2-pass loudnorm."""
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

        # Measure denoised speech spectrum for adaptive EQ, add gentle warmth, then widen to studio stereo.
        adaptive_eq = compute_adaptive_eq(stitched, sr)
        warm = apply_subtle_warmth(stitched)
        stereo = add_studio_width(warm, sr)
        write_wav(stitched_wav, stereo, sr)

        filter_chain = (
            f"{adaptive_eq},{voice_profile.ffmpeg_filter}"
            if adaptive_eq
            else voice_profile.ffmpeg_filter
        )
        apply_ffmpeg_filter(stitched_wav, shaped_wav, filter_chain)
        loudnorm_2pass_with_ffmpeg(
            shaped_wav,
            mastered_out,
            target_lufs=voice_profile.target_lufs,
            true_peak_dbtp=voice_profile.ceiling_dbtp,
        )
        export_with_ffmpeg(mastered_out, dst)
