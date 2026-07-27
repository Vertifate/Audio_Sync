from __future__ import annotations

import io
import json
import tarfile

import numpy as np
import pytest

from audio_sync.models import AlignmentBundle, TimeMapping, VideoAlignment
from audio_sync.timecodes import (
    TimecodeError,
    frame_directory_width,
    frame_positions,
    validate_timecodes_tar,
    write_timecodes_tar,
)


def _bundle(media_factory) -> AlignmentBundle:
    videos = [
        VideoAlignment(
            media=media_factory("cam1.mp4", duration=2.0, fps=29.97),
            output_name="cam1.mp4",
            timecode_key="cam1.jpg",
            mapping=TimeMapping(1.0, 0.0),
        ),
        VideoAlignment(
            media=media_factory("cam2.mp4", duration=2.0, fps=60.0),
            output_name="cam2.mp4",
            timecode_key="cam2.jpg",
            mapping=TimeMapping(1.0001, 0.1),
        ),
    ]
    return AlignmentBundle(
        generated_at="2026-01-01T00:00:00+00:00",
        input_dir="/input",
        reference_video=videos[0].media.path,
        reference_selection={},
        chirp={},
        parameters={},
        videos=videos,
        common_start=0.1,
        common_end=1.9,
        output_fps=10.0,
        frame_count=18,
    )


def test_frame_positions_are_float64(media_factory):
    bundle = _bundle(media_factory)
    positions = frame_positions(bundle, 0, 3)
    assert positions.dtype == np.float64
    assert positions.shape == (3, 2)
    assert positions[0, 0] == pytest.approx(0.997)
    assert positions[0, 1] == 0.0


def test_tar_is_streamed_in_frame_order_with_numeric_values(media_factory, tmp_path):
    bundle = _bundle(media_factory)
    output = write_timecodes_tar(bundle, tmp_path / "timecode.tar", chunk_size=3)
    validate_timecodes_tar(output, bundle)
    with tarfile.open(output) as archive:
        names = archive.getnames()
        assert names[0] == "frame000000/timecode.json"
        assert names[-1] == "frame000017/timecode.json"
        stream = archive.extractfile(names[1])
        raw_payload = stream.read()
        payload = json.loads(raw_payload)
    assert list(payload) == ["cam1.jpg", "cam2.jpg"]
    assert all(type(value) is float for value in payload.values())
    assert raw_payload.startswith(b'{\n  "cam1.jpg": ')
    assert b',\n  "cam2.jpg": ' in raw_payload
    assert raw_payload.endswith(b"\n")


def test_selected_timecodes_are_renumbered_with_local_fractional_mapping(media_factory, tmp_path):
    bundle = _bundle(media_factory)
    global_positions = frame_positions(bundle, 4, 9)

    bundle.select_frames(start_frame=4, end_frame=9)
    selected = frame_positions(bundle, 0, bundle.frame_count)
    expected = global_positions - np.floor(global_positions[0])
    np.testing.assert_allclose(selected, expected, rtol=0.0, atol=1e-12)
    assert np.all(selected[0] >= 0.0)
    assert np.all(selected[0] < 1.0)

    output = write_timecodes_tar(bundle, tmp_path / "selected.tar", chunk_size=2)
    with tarfile.open(output) as archive:
        names = archive.getnames()
        first = json.load(archive.extractfile(names[0]))
    assert names == [
        "frame000000/timecode.json",
        "frame000001/timecode.json",
        "frame000002/timecode.json",
        "frame000003/timecode.json",
        "frame000004/timecode.json",
    ]
    assert first["cam1.jpg"] == expected[0, 0]
    assert first["cam2.jpg"] == expected[0, 1]


def test_validation_rejects_incorrect_local_mapping(media_factory, tmp_path):
    bundle = _bundle(media_factory)
    source = write_timecodes_tar(bundle, tmp_path / "valid.tar")
    corrupted = tmp_path / "corrupted.tar"
    with tarfile.open(source) as input_archive, tarfile.open(corrupted, "w") as output_archive:
        for member in input_archive:
            stream = input_archive.extractfile(member)
            assert stream is not None
            data = stream.read()
            if member.name == "frame000000/timecode.json":
                payload = json.loads(data)
                payload["cam1.jpg"] += 100.0
                data = (json.dumps(payload, indent=2) + "\n").encode()
            member.size = len(data)
            output_archive.addfile(member, io.BytesIO(data))

    with pytest.raises(TimecodeError, match="Timecode mapping mismatch"):
        validate_timecodes_tar(corrupted, bundle)


@pytest.mark.parametrize("count,width", [(1, 6), (999_999, 6), (1_000_001, 7)])
def test_frame_width(count, width):
    assert frame_directory_width(count) == width
