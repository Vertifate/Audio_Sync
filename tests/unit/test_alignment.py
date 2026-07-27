from __future__ import annotations

import numpy as np
import pytest

from audio_sync.alignment import (
    calculate_common_interval,
    match_peak_sequences,
    robust_linear_fit,
)
from audio_sync.models import TimeMapping, VideoAlignment


def test_peak_matching_handles_large_start_offset_missing_and_false_peak():
    reference = np.asarray([1.0, 4.1, 8.4, 13.0, 19.2], dtype=np.float64)
    scale = 1.0002
    offset = -27.5
    source = (reference - offset) / scale
    source = np.asarray([source[0], source[1], source[3], source[4], 99.0], dtype=np.float64)

    match = match_peak_sequences(reference, source, window=0.03)
    fit = robust_linear_fit(match.source_times, match.reference_times, residual_threshold=0.01)

    assert match.source_times.size == 4
    assert fit.mapping.drift_scale == pytest.approx(scale, abs=1e-9)
    assert fit.mapping.offset_seconds == pytest.approx(offset, abs=1e-8)


def test_robust_fit_rejects_outlier():
    source = np.asarray([0.0, 10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    reference = source * np.float64(1.0001) + np.float64(0.25)
    reference[2] += 1.0
    fit = robust_linear_fit(source, reference, residual_threshold=0.02)
    assert fit.mapping.drift_scale == pytest.approx(1.0001, abs=1e-10)
    assert fit.mapping.offset_seconds == pytest.approx(0.25, abs=1e-10)
    assert fit.outlier_indices == [2]


def test_one_point_fit_is_low_information_offset_only():
    fit = robust_linear_fit([3.25], [1.5], residual_threshold=0.01)
    assert fit.mapping == TimeMapping(1.0, -1.75)
    assert fit.inlier_indices == [0]


def test_common_interval(media_factory):
    first = VideoAlignment(
        media=media_factory("a.mp4", duration=10.0),
        output_name="a.mp4",
        timecode_key="a.jpg",
        mapping=TimeMapping(1.0, 0.0),
    )
    second = VideoAlignment(
        media=media_factory("b.mp4", duration=8.0),
        output_name="b.mp4",
        timecode_key="b.jpg",
        mapping=TimeMapping(1.001, 1.0),
    )
    start, end = calculate_common_interval([first, second])
    assert start == 1.0
    assert end == pytest.approx(9.008)
