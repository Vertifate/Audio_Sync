from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .config import FORMAT_VERSION


def _finite_float(name: str, value: float) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return result


@dataclass(frozen=True)
class TimeMapping:
    """Map a source timeline onto a reference timeline using binary64 values."""

    drift_scale: float = 1.0
    offset_seconds: float = 0.0

    def __post_init__(self) -> None:
        scale = _finite_float("drift_scale", self.drift_scale)
        offset = _finite_float("offset_seconds", self.offset_seconds)
        if scale <= 0:
            raise ValueError("drift_scale must be greater than zero.")
        object.__setattr__(self, "drift_scale", scale)
        object.__setattr__(self, "offset_seconds", offset)

    def to_reference(self, source_time: float | np.ndarray) -> float | np.ndarray:
        if isinstance(source_time, np.ndarray):
            values = np.asarray(source_time, dtype=np.float64)
            return values * np.float64(self.drift_scale) + np.float64(self.offset_seconds)
        return float(source_time) * self.drift_scale + self.offset_seconds

    def to_source(self, reference_time: float | np.ndarray) -> float | np.ndarray:
        if isinstance(reference_time, np.ndarray):
            values = np.asarray(reference_time, dtype=np.float64)
            return (values - np.float64(self.offset_seconds)) / np.float64(self.drift_scale)
        return (float(reference_time) - self.offset_seconds) / self.drift_scale

    def source_frame(self, reference_time: float | np.ndarray, source_fps: float) -> float | np.ndarray:
        fps = _finite_float("source_fps", source_fps)
        if fps <= 0:
            raise ValueError("source_fps must be greater than zero.")
        result = self.to_source(reference_time)
        if isinstance(result, np.ndarray):
            return result * np.float64(fps)
        return result * fps


@dataclass(frozen=True)
class MediaInfo:
    path: str
    size: int
    modified_ns: int
    duration: float
    fps: float
    time_base: str
    width: int
    height: int
    video_codec: str
    audio_codec: str
    audio_sample_rate: int
    video_stream_index: int
    audio_stream_index: int
    start_time: float = 0.0
    audio_start_time: float = 0.0
    frame_count: int | None = None
    is_vfr: bool = False
    rotation: int = 0

    def __post_init__(self) -> None:
        for name in ("duration", "fps", "start_time", "audio_start_time"):
            object.__setattr__(self, name, _finite_float(name, getattr(self, name)))
        if self.duration <= 0 or self.fps <= 0:
            raise ValueError(f"Invalid duration/FPS for {self.path}.")
        if self.audio_sample_rate <= 0:
            raise ValueError(f"Invalid audio sample rate for {self.path}.")

    @property
    def identity(self) -> dict[str, Any]:
        return {
            "path": str(Path(self.path).resolve()),
            "size": self.size,
            "modified_ns": self.modified_ns,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> MediaInfo:
        return cls(**value)


@dataclass(frozen=True)
class DetectionPeak:
    time_seconds: float
    correlation: float
    prominence: float

    def __post_init__(self) -> None:
        for name in ("time_seconds", "correlation", "prominence"):
            object.__setattr__(self, name, _finite_float(name, getattr(self, name)))

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class FitQuality:
    confidence: str
    matched_count: int
    inlier_count: int
    outlier_count: int
    rms_error_seconds: float
    max_error_seconds: float
    coverage_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VideoAlignment:
    media: MediaInfo
    output_name: str
    timecode_key: str
    mapping: TimeMapping
    detected_peaks: list[DetectionPeak] = field(default_factory=list)
    matched_source_times: list[float] = field(default_factory=list)
    matched_reference_times: list[float] = field(default_factory=list)
    inlier_indices: list[int] = field(default_factory=list)
    outlier_indices: list[int] = field(default_factory=list)
    quality: FitQuality | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.media.path,
            "output_name": self.output_name,
            "timecode_key": self.timecode_key,
            "media": self.media.to_dict(),
            "detected_peaks": [peak.to_dict() for peak in self.detected_peaks],
            "matched_points": {
                "source_times": [float(v) for v in self.matched_source_times],
                "reference_times": [float(v) for v in self.matched_reference_times],
                "inlier_indices": self.inlier_indices,
                "outlier_indices": self.outlier_indices,
            },
            "drift_scale": float(self.mapping.drift_scale),
            "offset_seconds": float(self.mapping.offset_seconds),
            "quality": self.quality.to_dict() if self.quality else None,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> VideoAlignment:
        points = value.get("matched_points") or {}
        quality = value.get("quality")
        return cls(
            media=MediaInfo.from_dict(value["media"]),
            output_name=value["output_name"],
            timecode_key=value["timecode_key"],
            mapping=TimeMapping(value["drift_scale"], value["offset_seconds"]),
            detected_peaks=[DetectionPeak(**item) for item in value.get("detected_peaks", [])],
            matched_source_times=[float(v) for v in points.get("source_times", [])],
            matched_reference_times=[float(v) for v in points.get("reference_times", [])],
            inlier_indices=[int(v) for v in points.get("inlier_indices", [])],
            outlier_indices=[int(v) for v in points.get("outlier_indices", [])],
            quality=FitQuality(**quality) if quality else None,
        )


@dataclass
class AlignmentBundle:
    generated_at: str
    input_dir: str
    reference_video: str
    reference_selection: dict[str, Any]
    chirp: dict[str, Any]
    parameters: dict[str, Any]
    videos: list[VideoAlignment]
    common_start: float
    common_end: float
    output_fps: float
    frame_count: int
    frame_selection: dict[str, Any] = field(default_factory=dict)
    render: dict[str, Any] = field(default_factory=dict)
    format_version: str = FORMAT_VERSION

    def __post_init__(self) -> None:
        self.common_start = _finite_float("common_start", self.common_start)
        self.common_end = _finite_float("common_end", self.common_end)
        self.output_fps = _finite_float("output_fps", self.output_fps)
        if self.common_end <= self.common_start:
            raise ValueError("The common interval must have positive duration.")
        if self.output_fps <= 0 or self.frame_count <= 0:
            raise ValueError("Output FPS and frame count must be positive.")

    def select_frames(
        self,
        *,
        start_frame: int | None = None,
        end_frame: int | None = None,
        center_frames: int | None = None,
    ) -> tuple[int, int]:
        """Select an end-exclusive range on the original synchronized timeline.

        Output frames are always renumbered from zero. Reapplying the same global
        range is idempotent, including after a selected bundle has been saved and
        loaded again.
        """

        if start_frame is None and end_frame is None and center_frames is None:
            if self.frame_selection:
                return (
                    int(self.frame_selection["start_frame"]),
                    int(self.frame_selection["end_frame"]),
                )
            return 0, self.frame_count
        if center_frames is not None and (start_frame is not None or end_frame is not None):
            raise ValueError("--center-frames cannot be combined with --start-frame/--end-frame.")

        if self.frame_selection:
            selection_fps = _finite_float(
                "frame_selection.output_fps",
                self.frame_selection["output_fps"],
            )
            if not math.isclose(selection_fps, self.output_fps, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(
                    "Cannot change output FPS after selecting frames; restore the full range first."
                )
            full_start = _finite_float(
                "frame_selection.full_common_start_seconds",
                self.frame_selection["full_common_start_seconds"],
            )
            full_end = _finite_float(
                "frame_selection.full_common_end_seconds",
                self.frame_selection["full_common_end_seconds"],
            )
            full_count = int(self.frame_selection["full_frame_count"])
        else:
            full_start = self.common_start
            full_end = self.common_end
            full_count = self.frame_count

        def checked_index(name: str, value: int) -> int:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer.")
            return value

        if center_frames is not None:
            count = checked_index("center_frames", center_frames)
            if count <= 0 or count > full_count:
                raise ValueError(f"center_frames must be between 1 and {full_count}, got {count}.")
            selected_start = (full_count - count) // 2
            selected_end = selected_start + count
        else:
            selected_start = 0 if start_frame is None else checked_index("start_frame", start_frame)
            selected_end = full_count if end_frame is None else checked_index("end_frame", end_frame)
            if selected_start < 0:
                raise ValueError("start_frame must be non-negative.")
            if selected_end > full_count:
                raise ValueError(
                    f"end_frame exceeds the full synchronized frame count ({selected_end} > {full_count})."
                )
            if selected_end <= selected_start:
                raise ValueError(
                    "The frame range must satisfy 0 <= start_frame < end_frame <= full_frame_count."
                )

        previous = (
            self.common_start,
            self.common_end,
            self.frame_count,
            self.frame_selection,
        )
        if selected_start == 0 and selected_end == full_count:
            self.common_start = full_start
            self.common_end = full_end
            self.frame_count = full_count
            self.frame_selection = {}
        else:
            self.common_start = full_start + selected_start / self.output_fps
            self.common_end = full_start + selected_end / self.output_fps
            self.frame_count = selected_end - selected_start
            self.frame_selection = {
                "start_frame": selected_start,
                "end_frame": selected_end,
                "full_frame_count": full_count,
                "full_common_start_seconds": float(full_start),
                "full_common_end_seconds": float(full_end),
                "output_fps": float(self.output_fps),
                "indexing": "zero-based, end-exclusive",
            }
        current = (
            self.common_start,
            self.common_end,
            self.frame_count,
            self.frame_selection,
        )
        if current != previous:
            # Existing rendered paths describe a different output timeline.
            self.render = {}
        return selected_start, selected_end

    def to_dict(self) -> dict[str, Any]:
        output: dict[str, Any] = {
            "fps": float(self.output_fps),
            "frame_count": self.frame_count,
        }
        if self.frame_selection:
            output["frame_selection"] = self.frame_selection
        output.update(self.render)
        return {
            "format_version": self.format_version,
            "generated_at": self.generated_at,
            "run": {
                "input_dir": self.input_dir,
                "parameters": self.parameters,
            },
            "reference_video": self.reference_video,
            "reference_selection": self.reference_selection,
            "chirp": self.chirp,
            "videos": [video.to_dict() for video in self.videos],
            "common_interval": {
                "start_seconds": float(self.common_start),
                "end_seconds": float(self.common_end),
                "duration_seconds": float(self.common_end - self.common_start),
            },
            "output": output,
        }

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(self.to_dict(), stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.replace(target)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> AlignmentBundle:
        interval = value["common_interval"]
        output = value["output"]
        run = value.get("run", {})
        known_output = {"fps", "frame_count", "frame_selection"}
        return cls(
            format_version=value.get("format_version", FORMAT_VERSION),
            generated_at=value["generated_at"],
            input_dir=run.get("input_dir", ""),
            parameters=run.get("parameters", {}),
            reference_video=value["reference_video"],
            reference_selection=value.get("reference_selection", {}),
            chirp=value.get("chirp", {}),
            videos=[VideoAlignment.from_dict(item) for item in value["videos"]],
            common_start=interval["start_seconds"],
            common_end=interval["end_seconds"],
            output_fps=output["fps"],
            frame_count=int(output["frame_count"]),
            frame_selection=output.get("frame_selection", {}),
            render={key: item for key, item in output.items() if key not in known_output},
        )

    @classmethod
    def load(cls, path: str | Path) -> AlignmentBundle:
        with Path(path).open("r", encoding="utf-8") as stream:
            return cls.from_dict(json.load(stream))
