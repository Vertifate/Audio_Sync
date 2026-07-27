from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv", ".avi", ".m4v")
FORMAT_VERSION = "1.0"
CACHE_VERSION = "1"


def conservative_workers() -> int:
    """Return a default that leaves headroom for FFmpeg and numeric libraries."""
    return max(1, min(4, (os.cpu_count() or 2) // 2))


@dataclass(frozen=True)
class ChirpConfig:
    duration: float = 0.3
    start_frequency: float = 2_000.0
    end_frequency: float = 6_000.0
    sample_rate: int = 48_000
    threshold: float = 0.35
    minimum_peak_distance: float = 1.0
    reference_audio: str | None = None

    def validate(self) -> None:
        if not math.isfinite(self.duration) or self.duration <= 0:
            raise ValueError("Chirp duration must be a positive finite number.")
        if self.sample_rate <= 0:
            raise ValueError("Analysis sample rate must be positive.")
        nyquist = self.sample_rate / 2.0
        if not (0 < self.start_frequency < self.end_frequency < nyquist):
            raise ValueError("Chirp frequencies must satisfy 0 < start < end < sample_rate / 2.")
        if not (0.0 < self.threshold <= 1.0):
            raise ValueError("Detection threshold must be in the interval (0, 1].")
        if self.minimum_peak_distance <= 0:
            raise ValueError("Minimum peak distance must be positive.")
        if self.reference_audio and not Path(self.reference_audio).is_file():
            raise ValueError(f"Reference Chirp audio does not exist: {self.reference_audio}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AnalysisConfig:
    chirp: ChirpConfig = ChirpConfig()
    match_window: float = 0.15
    ransac_threshold: float = 0.02
    recursive: bool = False
    workers: int = conservative_workers()
    reference_video: str | None = None
    cache_dir: str | None = None
    force: bool = False

    def validate(self) -> None:
        self.chirp.validate()
        if self.match_window <= 0:
            raise ValueError("Peak matching window must be positive.")
        if self.ransac_threshold <= 0:
            raise ValueError("RANSAC residual threshold must be positive.")
        if self.workers <= 0:
            raise ValueError("Worker count must be positive.")


@dataclass(frozen=True)
class RenderConfig:
    output_fps: float | None = None
    video_codec: str = "libx264"
    crf: int = 18
    preset: str = "medium"
    pixel_format: str = "yuv420p"
    keep_audio: bool = False
    audio_codec: str = "aac"
    audio_bitrate: str = "192k"
    ffmpeg_threads: int = 2
    workers: int = 1
    fallback_to_cpu: bool = True
    overwrite: bool = True
    start_frame: int | None = None
    end_frame: int | None = None
    center_frames: int | None = None
    full_gpu: bool = False
    gpu_devices: tuple[int, ...] = (0,)

    def validate(self) -> None:
        if self.output_fps is not None and (not math.isfinite(self.output_fps) or self.output_fps <= 0):
            raise ValueError("Output FPS must be a positive finite number.")
        if not (0 <= self.crf <= 63):
            raise ValueError("CRF must be between 0 and 63.")
        if self.ffmpeg_threads <= 0 or self.workers <= 0:
            raise ValueError("Render worker and FFmpeg thread counts must be positive.")
        if self.center_frames is not None and (self.start_frame is not None or self.end_frame is not None):
            raise ValueError("--center-frames cannot be combined with --start-frame/--end-frame.")
        for name in ("start_frame", "end_frame", "center_frames"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
                raise ValueError(f"{name} must be an integer.")
        if self.start_frame is not None and self.start_frame < 0:
            raise ValueError("start_frame must be non-negative.")
        if self.end_frame is not None and self.end_frame <= 0:
            raise ValueError("end_frame must be positive.")
        if self.center_frames is not None and self.center_frames <= 0:
            raise ValueError("center_frames must be positive.")
        if self.start_frame is not None and self.end_frame is not None and self.end_frame <= self.start_frame:
            raise ValueError("end_frame must be greater than start_frame.")
        invalid_gpu = any(
            isinstance(device, bool) or not isinstance(device, int) or device < 0
            for device in self.gpu_devices
        )
        if invalid_gpu:
            raise ValueError("gpu_devices must contain non-negative integer device indices.")
        if len(set(self.gpu_devices)) != len(self.gpu_devices):
            raise ValueError("gpu_devices must not contain duplicates.")
        if self.full_gpu:
            if not self.video_codec.endswith("_nvenc"):
                raise ValueError("full_gpu currently requires an NVIDIA NVENC video codec.")
            if not self.gpu_devices:
                raise ValueError("full_gpu requires at least one CUDA device.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
