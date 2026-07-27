from __future__ import annotations

import numpy as np

from audio_sync.chirp import ChirpDetector, generate_chirp
from audio_sync.config import ChirpConfig


def test_generated_chirp_is_binary64_and_normalized():
    config = ChirpConfig(duration=0.1, sample_rate=16_000, start_frequency=800, end_frequency=3000)
    chirp = generate_chirp(config)
    assert chirp.dtype == np.float64
    assert chirp.size == 1600
    assert np.max(np.abs(chirp)) == 1.0


def test_detector_finds_chirps_in_noise():
    config = ChirpConfig(
        duration=0.08,
        sample_rate=16_000,
        start_frequency=900,
        end_frequency=3500,
        threshold=0.5,
        minimum_peak_distance=0.3,
    )
    detector = ChirpDetector(config)
    generator = np.random.default_rng(42)
    audio = generator.normal(0.0, 0.01, size=3 * config.sample_rate).astype(np.float64)
    expected = [0.4, 1.25, 2.4]
    chirp = generate_chirp(config)
    for start_time in expected:
        index = int(start_time * config.sample_rate)
        audio[index : index + chirp.size] += chirp * np.float64(0.8)

    result = detector.detect(audio, chunk_seconds=1.0)
    actual = [peak.time_seconds for peak in result.peaks]
    assert len(actual) == len(expected)
    np.testing.assert_allclose(actual, expected, atol=2.0 / config.sample_rate)
    assert all(isinstance(value, float) for value in actual)


def test_chunk_boundary_does_not_drop_or_duplicate_chirp():
    config = ChirpConfig(
        duration=0.08,
        sample_rate=16_000,
        start_frequency=900,
        end_frequency=3500,
        threshold=0.5,
        minimum_peak_distance=0.3,
    )
    detector = ChirpDetector(config)
    audio = np.zeros(2 * config.sample_rate, dtype=np.float64)
    chirp = generate_chirp(config)
    expected = [0.95, 1.5]
    for start_time in expected:
        index = int(start_time * config.sample_rate)
        audio[index : index + chirp.size] = chirp

    result = detector.detect(audio, chunk_seconds=1.0)
    assert len(result.peaks) == 2
    np.testing.assert_allclose(
        [peak.time_seconds for peak in result.peaks],
        expected,
        atol=2.0 / config.sample_rate,
    )
