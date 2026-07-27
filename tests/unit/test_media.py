from __future__ import annotations

import pytest

from audio_sync.media import MediaError, discover_videos, output_identities, require_ffmpeg


def test_discovery_is_stable_and_non_recursive_by_default(tmp_path):
    (tmp_path / "B.MOV").touch()
    (tmp_path / "a.mp4").touch()
    (tmp_path / "ignore.txt").touch()
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "c.mkv").touch()

    flat = discover_videos(tmp_path)
    recursive = discover_videos(tmp_path, recursive=True)
    assert [path.name for path in flat] == ["a.mp4", "B.MOV"]
    assert [path.name for path in recursive] == ["a.mp4", "B.MOV", "c.mkv"]


def test_output_names_are_unique_and_stable(media_factory):
    media = [
        media_factory("cam.mp4"),
        media_factory("cam.mov"),
        media_factory("CAM.mkv"),
    ]
    identities = output_identities(media)
    values = list(identities.values())
    assert values == [
        ("cam.MOV", "cam.jpg"),
        ("cam_2.MOV", "cam_2.jpg"),
        ("CAM_3.MOV", "CAM_3.jpg"),
    ]


def test_output_names_keep_only_leading_three_digit_video_number(media_factory):
    media = [
        media_factory("001_20260723_223822_116.MOV"),
        media_factory("002-camera.mov"),
        media_factory("010.mkv"),
        media_factory("camera_left.MOV"),
        media_factory("20260723_recording.MOV"),
    ]

    assert list(output_identities(media).values()) == [
        ("001.MOV", "001.jpg"),
        ("002.MOV", "002.jpg"),
        ("010.MOV", "010.jpg"),
        ("camera_left.MOV", "camera_left.jpg"),
        ("20260723_recording.MOV", "20260723_recording.jpg"),
    ]


def test_duplicate_three_digit_video_numbers_are_rejected(media_factory):
    media = [
        media_factory("001_camera_a.MOV"),
        media_factory("001_camera_b.MOV"),
    ]

    with pytest.raises(MediaError, match="Duplicate three-digit video number '001'"):
        output_identities(media)


def test_ffmpeg_directory_override_is_explicit_and_stable(tmp_path, monkeypatch):
    tool_dir = tmp_path / "ffmpeg-bin"
    tool_dir.mkdir()
    for name in ("ffmpeg", "ffprobe"):
        path = tool_dir / name
        path.touch(mode=0o755)
    monkeypatch.setenv("AUDIO_SYNC_FFMPEG_DIR", str(tool_dir))

    ffmpeg, ffprobe = require_ffmpeg()

    assert ffmpeg == str((tool_dir / "ffmpeg").resolve())
    assert ffprobe == str((tool_dir / "ffprobe").resolve())


def test_ffmpeg_directory_override_rejects_incomplete_installation(tmp_path, monkeypatch):
    tool_dir = tmp_path / "ffmpeg-bin"
    tool_dir.mkdir()
    (tool_dir / "ffmpeg").touch(mode=0o755)
    monkeypatch.setenv("AUDIO_SYNC_FFMPEG_DIR", str(tool_dir))

    with pytest.raises(MediaError, match="missing or not executable: ffprobe"):
        require_ffmpeg()
