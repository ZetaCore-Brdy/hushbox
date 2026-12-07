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
from audio_core.mastering import master_audio, remove_dc_offset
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
    chunk_seconds: float = 15.0,
    overlap_seconds: float = 2.0,
    target_lufs: float = -16.0,
    ceiling_dbtp: float = -1.0,
    apply_mastering: bool = True,
    on_chunk_done: ProgressFn | None = None,
) -> np.ndarray:
    """Run in-memory DSP pipeline: DC clean -> chunk -> enhance -> OLA stitch [-> master]."""
    cleaned = remove_dc_offset(audio)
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
    max_duration_seconds: float = 3600.0,
    on_chunk_done: ProgressFn | None = None,
) -> None:
    """Run end-to-end file pipeline: ffprobe -> canonicalize -> enhance -> profile EQ/comp -> master."""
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
            apply_mastering=False,
            on_chunk_done=on_chunk_done,
        )
        write_wav(stitched_wav, stitched, sr)

        # Apply profile EQ/compression before final LUFS + true-peak mastering.
        apply_ffmpeg_filter(stitched_wav, shaped_wav, voice_profile.ffmpeg_filter)
        shaped, sr = read_wav(shaped_wav)
        mastered = master_audio(
            shaped,
            sr,
            target_lufs=voice_profile.target_lufs,
            ceiling_dbtp=voice_profile.ceiling_dbtp,
        )
        write_wav(mastered_out, mastered, sr)
        export_with_ffmpeg(mastered_out, dst)
