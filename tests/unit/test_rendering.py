from __future__ import annotations

from audio_sync.config import RenderConfig
from audio_sync.rendering import _video_encoding_arguments


def test_cpu_encoding_arguments_include_quality_and_pixel_format():
    config = RenderConfig(video_codec="libx264", preset="fast", crf=20, pixel_format="yuv420p")

    assert _video_encoding_arguments(config, None) == [
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
    ]


def test_full_gpu_encoding_arguments_keep_frames_on_assigned_device():
    config = RenderConfig(
        video_codec="h264_nvenc",
        preset="p5",
        crf=18,
        full_gpu=True,
        gpu_devices=(0, 1),
    )

    arguments = _video_encoding_arguments(config, 1)

    assert arguments == [
        "-c:v",
        "h264_nvenc",
        "-preset",
        "p5",
        "-gpu",
        "1",
        "-rc:v",
        "vbr",
        "-cq:v",
        "18",
        "-spatial-aq",
        "1",
    ]
    assert "-pix_fmt" not in arguments
