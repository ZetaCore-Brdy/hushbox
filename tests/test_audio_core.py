from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packages"))

from audio_core.chunking import Chunk, split_audio, stitch_chunks
from audio_core.mastering import (
    add_studio_width,
    apply_subtle_warmth,
    compute_adaptive_eq,
    limit_peak,
    prelevel_input,
    remove_dc_offset,
)
from audio_core.pipeline import enhance_buffer
from audio_core.profiles import PROFILES, get_profile


class TestAudioCore(unittest.TestCase):
    def test_split_and_stitch_unity_reconstruction(self) -> None:
        sr = 48000
        # 37.3s stereo signal exercises multiple overlaps + partial tail chunk.
        n = int(37.3 * sr)
        t = np.arange(n, dtype=np.float32) / sr
        audio = np.stack(
            [0.4 * np.sin(2 * np.pi * 440 * t), 0.3 * np.cos(2 * np.pi * 880 * t)],
            axis=1,
        )

        chunks = split_audio(audio, sample_rate=sr, chunk_seconds=10.0, overlap_seconds=2.0)
        self.assertGreater(len(chunks), 3)

        rebuilt = stitch_chunks(chunks, total_samples=n)
        self.assertEqual(rebuilt.shape, audio.shape)
        np.testing.assert_allclose(rebuilt, audio, atol=1e-5)

    def test_short_audio_single_chunk(self) -> None:
        sr = 48000
        audio = np.random.default_rng(0).standard_normal((sr * 2, 1)).astype(np.float32) * 0.1
        chunks = split_audio(audio, sample_rate=sr, chunk_seconds=15.0, overlap_seconds=2.0)
        self.assertEqual(len(chunks), 1)
        rebuilt = stitch_chunks(chunks, total_samples=audio.shape[0])
        np.testing.assert_allclose(rebuilt, audio, atol=1e-6)

    def test_stitch_detects_sample_count_drift(self) -> None:
        bad = Chunk(index=0, start=0, end=100, audio=np.zeros((99, 1), dtype=np.float32))
        with self.assertRaises(ValueError):
            stitch_chunks([bad], total_samples=100)

    def test_dc_offset_and_peak_ceiling(self) -> None:
        sr = 48000
        t = np.arange(sr, dtype=np.float32) / sr
        hot_signal = (1.5 * np.sin(2 * np.pi * 1000 * t) + 0.25)[:, np.newaxis]

        centered = remove_dc_offset(hot_signal)
        self.assertAlmostEqual(float(np.mean(centered)), 0.0, places=5)

        limited = limit_peak(centered, ceiling_db=-1.5)
        ceiling_linear = 10.0 ** (-1.5 / 20.0)
        self.assertLessEqual(float(np.max(np.abs(limited))), ceiling_linear + 1e-4)

    def test_prelevel_and_full_buffer_pipeline(self) -> None:
        sr = 48000
        t = np.arange(sr * 5, dtype=np.float32) / sr
        quiet = (0.02 * np.sin(2 * np.pi * 300 * t))[:, np.newaxis]

        seen: list[tuple[int, int]] = []
        out = enhance_buffer(
            quiet,
            sample_rate=sr,
            chunk_seconds=2.0,
            overlap_seconds=0.5,
            target_dbfs=-18.0,
            ceiling_db=-1.5,
            on_chunk_done=lambda done, total: seen.append((done, total)),
        )
        self.assertEqual(out.shape, quiet.shape)
        self.assertEqual(seen[-1][0], seen[-1][1])
        out_dbfs = 20.0 * np.log10(float(np.sqrt(np.mean(out**2))) + 1e-12)
        self.assertAlmostEqual(out_dbfs, -18.0, delta=0.5)

    def test_silence_does_not_amplify_noise(self) -> None:
        sr = 48000
        silence = np.zeros((sr * 2, 1), dtype=np.float32)
        out = prelevel_input(silence, sample_rate=sr, target_dbfs=-22.0)
        self.assertEqual(float(np.max(np.abs(out))), 0.0)

    def test_profiles_registry_and_validation(self) -> None:
        self.assertEqual(set(PROFILES.keys()), {"podcast", "storyteller", "trailer", "product_demo"})
        self.assertEqual(get_profile("trailer").target_lufs, -15.0)
        with self.assertRaises(ValueError):
            get_profile("nonexistent")

    def test_adaptive_eq_warmth_and_mono_compatible_studio_width(self) -> None:
        sr = 48000
        t = np.arange(sr * 2, dtype=np.float32) / sr
        # Boomy, dull signal (strong 190 Hz, almost zero >2.5 kHz) should trigger cut + presence lift.
        boomy_dull = (0.3 * np.sin(2 * np.pi * 190 * t) + 0.05 * np.sin(2 * np.pi * 600 * t))[:, np.newaxis]
        eq = compute_adaptive_eq(boomy_dull, sr)
        self.assertIn("equalizer=f=195", eq)
        self.assertIn("equalizer=f=3600", eq)

        warm = apply_subtle_warmth(boomy_dull)
        self.assertEqual(warm.shape, boomy_dull.shape)
        self.assertLessEqual(float(np.max(np.abs(warm))), 1.0)

        stereo = add_studio_width(warm, sr)
        self.assertEqual(stereo.shape, (sr * 2, 2))
        # Mid-Side stereo must sum back to the exact original mono signal with zero comb-filtering.
        mono_sum = 0.5 * (stereo[:, 0] + stereo[:, 1])
        np.testing.assert_allclose(mono_sum, warm[:, 0], atol=1e-5)
        self.assertGreater(float(np.max(np.abs(stereo[:, 0] - stereo[:, 1]))), 1e-4)


if __name__ == "__main__":
    unittest.main()
