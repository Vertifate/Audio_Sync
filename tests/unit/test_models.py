from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from audio_sync.models import AlignmentBundle, TimeMapping, VideoAlignment
from audio_sync.validation import validate_bundle


def test_time_mapping_round_trip_uses_float64():
    mapping = TimeMapping(drift_scale=1.000123456789, offset_seconds=-12.345678901234)
    source = np.asarray([0.0, 1.25, 9999.125], dtype=np.float64)
    reference = mapping.to_reference(source)
    restored = mapping.to_source(reference)

    assert reference.dtype == np.float64
    assert restored.dtype == np.float64
    np.testing.assert_allclose(restored, source, rtol=0.0, atol=2e-12)


def test_source_frame_remains_fractional():
    mapping = TimeMapping(drift_scale=1.0001, offset_seconds=0.125)
    frame = mapping.source_frame(1.0, 29.97)
    assert isinstance(frame, float)
    assert frame == pytest.approx(((1.0 - 0.125) / 1.0001) * 29.97)
    assert not frame.is_integer()


def test_json_float_round_trip_preserves_binary64():
    value = 0.23515680000000003
    restored = json.loads(json.dumps({"value": value}))["value"]
    assert restored == value


@pytest.mark.parametrize("scale", [0.0, -1.0, float("inf"), float("nan")])
def test_invalid_mapping_rejected(scale):
    with pytest.raises(ValueError):
        TimeMapping(scale, 0.0)


def test_alignment_json_round_trip_preserves_mapping(media_factory, tmp_path):
    video = VideoAlignment(
        media=media_factory("camera.mp4"),
        output_name="camera.mp4",
        timecode_key="camera.jpg",
        mapping=TimeMapping(1.000000123456789, -0.123456789012345),
    )
    bundle = AlignmentBundle(
        generated_at="2026-01-01T00:00:00+00:00",
        input_dir="/input",
        reference_video=video.media.path,
        reference_selection={"mode": "explicit"},
        chirp={},
        parameters={},
        videos=[video],
        common_start=0.0,
        common_end=1.0,
        output_fps=30.0,
        frame_count=30,
    )
    path = tmp_path / "alignment_results.json"
    bundle.save(path)
    restored = AlignmentBundle.load(path)

    assert restored.videos[0].mapping == video.mapping
    assert Path(path).is_file()


def test_frame_selection_is_global_idempotent_and_serialized(media_factory, tmp_path):
    video = VideoAlignment(
        media=media_factory("camera.mp4", duration=2.0, fps=30.0),
        output_name="camera.mp4",
        timecode_key="camera.jpg",
        mapping=TimeMapping(),
    )
    second_video = VideoAlignment(
        media=media_factory("camera2.mp4", duration=2.0, fps=30.0),
        output_name="camera2.mp4",
        timecode_key="camera2.jpg",
        mapping=TimeMapping(),
    )
    bundle = AlignmentBundle(
        generated_at="2026-01-01T00:00:00+00:00",
        input_dir="/input",
        reference_video=video.media.path,
        reference_selection={},
        chirp={},
        parameters={},
        videos=[video, second_video],
        common_start=0.1,
        common_end=1.9,
        output_fps=10.0,
        frame_count=18,
    )
    bundle.render = {"synchronized_videos": ["/old/output.mp4"]}

    assert bundle.select_frames(start_frame=4, end_frame=12) == (4, 12)
    assert bundle.common_start == pytest.approx(0.5)
    assert bundle.common_end == pytest.approx(1.3)
    assert bundle.frame_count == 8
    assert bundle.render == {}
    assert bundle.frame_selection["start_frame"] == 4
    assert bundle.frame_selection["end_frame"] == 12
    assert bundle.frame_selection["full_frame_count"] == 18
    validate_bundle(bundle)

    path = tmp_path / "selected.json"
    bundle.save(path)
    restored = AlignmentBundle.load(path)
    restored.render = {"marker": "preserved"}
    assert restored.select_frames(start_frame=4, end_frame=12) == (4, 12)
    assert restored.render == {"marker": "preserved"}
    assert restored.frame_count == 8
    assert restored.to_dict()["output"]["frame_selection"]["indexing"] == ("zero-based, end-exclusive")

    assert restored.select_frames(start_frame=0, end_frame=18) == (0, 18)
    assert restored.common_start == pytest.approx(0.1)
    assert restored.common_end == pytest.approx(1.9)
    assert restored.frame_count == 18
    assert restored.frame_selection == {}


def test_center_frame_selection_and_invalid_ranges(media_factory):
    video = VideoAlignment(
        media=media_factory("camera.mp4", duration=2.0),
        output_name="camera.mp4",
        timecode_key="camera.jpg",
        mapping=TimeMapping(),
    )
    bundle = AlignmentBundle(
        generated_at="2026-01-01T00:00:00+00:00",
        input_dir="/input",
        reference_video=video.media.path,
        reference_selection={},
        chirp={},
        parameters={},
        videos=[video],
        common_start=0.0,
        common_end=2.0,
        output_fps=10.0,
        frame_count=20,
    )

    assert bundle.select_frames(center_frames=7) == (6, 13)
    assert bundle.frame_count == 7
    with pytest.raises(ValueError, match="cannot be combined"):
        bundle.select_frames(start_frame=1, center_frames=4)
    with pytest.raises(ValueError, match="exceeds"):
        bundle.select_frames(start_frame=0, end_frame=21)
    with pytest.raises(ValueError, match="must satisfy"):
        bundle.select_frames(start_frame=10, end_frame=10)
