from __future__ import annotations

import pytest

from audio_sync.models import MediaInfo


@pytest.fixture
def media_factory(tmp_path):
    def factory(name: str, *, duration: float = 10.0, fps: float = 30.0) -> MediaInfo:
        path = tmp_path / name
        path.touch()
        stat = path.stat()
        return MediaInfo(
            path=str(path),
            size=stat.st_size,
            modified_ns=stat.st_mtime_ns,
            duration=duration,
            fps=fps,
            time_base="1/30000",
            width=640,
            height=360,
            video_codec="h264",
            audio_codec="aac",
            audio_sample_rate=48_000,
            video_stream_index=0,
            audio_stream_index=1,
        )

    return factory
