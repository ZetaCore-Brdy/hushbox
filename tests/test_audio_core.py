from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packages"))

from audio_core.chunking import Chunk, split_audio, stitch_chunks
from audio_core.mastering import (
    limit_true_peak,
    measure_true_peak,
    normalize_loudness,
    remove_dc_offset,
)
from audio_core.pipeline import enhance_buffer
from audio_core.profiles import PROFILES, get_profile

HAS_PYLOUDNORM = importlib.util.find_spec("pyloudnorm") is not None


class TestAudioCore(unittest.TestCase):
    def test_split_and_stitch_unity_reconstruction(self) -> None:
        sr = 48000
        # 37.3s stereo signal exercises multiple overlaps + partial tail chunk.
        n = int(37.3 * sr)
        t = np.arange(n, dtype=np.float32) / sr
        audio = np.stack([0.4 * np.sin(2 * np.pi * 440 * t), 0.3 * np.cos(2 * np.pi * 880 * t)], axis=1)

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

    def test_dc_offset_and_true_peak_ceiling(self) -> None:
        sr = 48000
        t = np.arange(sr, dtype=np.float32) / sr
        hot_signal = (1.5 * np.sin(2 * np.pi * 1000 * t) + 0.25)[:, np.newaxis]

        centered = remove_dc_offset(hot_signal)
        self.assertAlmostEqual(float(np.mean(centered)), 0.0, places=5)

        limited = limit_true_peak(centered, ceiling_dbtp=-1.0)
        ceiling_linear = 10.0 ** (-1.0 / 20.0)
        self.assertLessEqual(measure_true_peak(limited), ceiling_linear + 1e-3)

    @unittest.skipUnless(HAS_PYLOUDNORM, "pyloudnorm not installed in host Python")
    def test_lufs_normalization_and_full_buffer_pipeline(self) -> None:
        import pyloudnorm as pyln

        sr = 48000
        t = np.arange(sr * 5, dtype=np.float32) / sr
        quiet = (0.02 * np.sin(2 * np.pi * 300 * t))[:, np.newaxis]

        seen: list[tuple[int, int]] = []
        out = enhance_buffer(
            quiet,
            sample_rate=sr,
            chunk_seconds=2.0,
            overlap_seconds=0.5,
            target_lufs=-16.0,
            ceiling_dbtp=-1.0,
            on_chunk_done=lambda done, total: seen.append((done, total)),
        )
        self.assertEqual(out.shape, quiet.shape)
        self.assertEqual(seen[-1][0], seen[-1][1])

        measured = float(pyln.Meter(sr).integrated_loudness(out))
        self.assertAlmostEqual(measured, -16.0, delta=0.5)

    @unittest.skipUnless(HAS_PYLOUDNORM, "pyloudnorm not installed in host Python")
    def test_silence_does_not_amplify_noise(self) -> None:
        sr = 48000
        silence = np.zeros((sr * 2, 1), dtype=np.float32)
        out = normalize_loudness(silence, sample_rate=sr, target_lufs=-16.0)
        self.assertEqual(float(np.max(np.abs(out))), 0.0)


    def test_profiles_registry_and_validation(self) -> None:
        self.assertEqual(set(PROFILES.keys()), {"podcast", "storyteller", "trailer", "product_demo"})
        self.assertEqual(get_profile("trailer").target_lufs, -14.0)
        with self.assertRaises(ValueError):
            get_profile("nonexistent")


if __name__ == "__main__":
    unittest.main()
