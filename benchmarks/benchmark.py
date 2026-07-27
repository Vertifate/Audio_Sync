"""Small, repeatable analysis and TAR throughput benchmark."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import numpy as np

from audio_sync.chirp import ChirpDetector, generate_chirp
from audio_sync.config import ChirpConfig
from audio_sync.models import AlignmentBundle, MediaInfo, TimeMapping, VideoAlignment
from audio_sync.timecodes import write_timecodes_tar


def _media(path: str, fps: float, duration: float) -> MediaInfo:
    return MediaInfo(
        path=path,
        size=0,
        modified_ns=0,
        duration=duration,
        fps=fps,
        time_base="1/90000",
        width=1920,
        height=1080,
        video_codec="h264",
        audio_codec="aac",
        audio_sample_rate=48_000,
        video_stream_index=0,
        audio_stream_index=1,
    )


def main() -> None:
    duration = 120.0
    config = ChirpConfig(
        duration=0.1,
        sample_rate=16_000,
        start_frequency=1000,
        end_frequency=5000,
        threshold=0.45,
        minimum_peak_distance=1.0,
    )
    generator = np.random.default_rng(2026)
    audio = generator.normal(0.0, 0.01, int(duration * config.sample_rate)).astype(np.float64)
    chirp = generate_chirp(config)
    for second in np.arange(2.0, duration - 1.0, 7.3):
        index = int(second * config.sample_rate)
        audio[index : index + chirp.size] += chirp
    detector = ChirpDetector(config)
    started = time.perf_counter()
    detection = detector.detect(audio)
    detection_seconds = time.perf_counter() - started

    videos = [
        VideoAlignment(
            media=_media("/benchmark/camera01.mp4", 29.97, duration),
            output_name="camera01.MOV",
            timecode_key="camera01.jpg",
            mapping=TimeMapping(),
        ),
        VideoAlignment(
            media=_media("/benchmark/camera02.mp4", 60.0, duration),
            output_name="camera02.MOV",
            timecode_key="camera02.jpg",
            mapping=TimeMapping(1.00001, 0.1),
        ),
    ]
    frame_count = int((duration - 0.2) * 30.0)
    bundle = AlignmentBundle(
        generated_at="benchmark",
        input_dir="/benchmark",
        reference_video=videos[0].media.path,
        reference_selection={},
        chirp={},
        parameters={},
        videos=videos,
        common_start=0.1,
        common_end=duration - 0.1,
        output_fps=30.0,
        frame_count=frame_count,
    )
    with tempfile.TemporaryDirectory(prefix="audio-sync-benchmark-") as directory:
        started = time.perf_counter()
        path = write_timecodes_tar(bundle, Path(directory) / "timecode.tar")
        tar_seconds = time.perf_counter() - started
        tar_bytes = path.stat().st_size

    metrics = {
        "audio_duration_seconds": duration,
        "detected_peaks": len(detection.peaks),
        "analysis_wall_seconds": detection_seconds,
        "analysis_realtime_multiple": duration / detection_seconds,
        "timecode_frames": frame_count,
        "timecode_wall_seconds": tar_seconds,
        "timecode_frames_per_second": frame_count / tar_seconds,
        "tar_bytes": tar_bytes,
    }
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
