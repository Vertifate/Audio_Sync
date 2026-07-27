from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from .models import AlignmentBundle
from .rendering import validate_rendered_outputs
from .timecodes import validate_timecodes_tar


@dataclass(frozen=True)
class ValidationSummary:
    alignment_path: str
    video_count: int
    frame_count: int
    videos_validated: int
    timecodes_validated: bool


def validate_bundle(bundle: AlignmentBundle) -> None:
    if len(bundle.videos) < 2:
        raise ValueError("An alignment bundle must contain at least two videos.")
    if not any(video.media.path == bundle.reference_video for video in bundle.videos):
        raise ValueError("The reference video is not present in the alignment list.")
    if len({video.output_name.casefold() for video in bundle.videos}) != len(bundle.videos):
        raise ValueError("Synchronized output names are not unique.")
    if len({video.timecode_key.casefold() for video in bundle.videos}) != len(bundle.videos):
        raise ValueError("Timecode keys are not unique.")
    expected_count = int(math.floor((bundle.common_end - bundle.common_start) * bundle.output_fps + 1e-9))
    if expected_count != bundle.frame_count:
        raise ValueError(f"Alignment frame count is inconsistent: {bundle.frame_count} != {expected_count}.")
    if bundle.frame_selection:
        selection = bundle.frame_selection
        required = {
            "start_frame",
            "end_frame",
            "full_frame_count",
            "full_common_start_seconds",
            "full_common_end_seconds",
            "output_fps",
        }
        missing = required.difference(selection)
        if missing:
            raise ValueError(f"Frame selection metadata is missing fields: {sorted(missing)}.")
        start_frame = int(selection["start_frame"])
        end_frame = int(selection["end_frame"])
        full_count = int(selection["full_frame_count"])
        selection_fps = float(selection["output_fps"])
        full_start = float(selection["full_common_start_seconds"])
        full_end = float(selection["full_common_end_seconds"])
        if not (0 <= start_frame < end_frame <= full_count):
            raise ValueError("Frame selection bounds are invalid.")
        if bundle.frame_count != end_frame - start_frame:
            raise ValueError("Selected frame count does not match the frame selection bounds.")
        if not math.isclose(selection_fps, bundle.output_fps, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("Frame selection FPS does not match the output FPS.")
        expected_start = full_start + start_frame / bundle.output_fps
        expected_end = full_start + end_frame / bundle.output_fps
        if not math.isclose(bundle.common_start, expected_start, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("Selected common start does not match frame selection metadata.")
        if not math.isclose(bundle.common_end, expected_end, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("Selected common end does not match frame selection metadata.")
        if full_end <= full_start:
            raise ValueError("Full common interval in frame selection metadata is invalid.")
    for video in bundle.videos:
        start = video.mapping.offset_seconds
        end = start + video.media.duration * video.mapping.drift_scale
        if bundle.common_start < start - 1e-9 or bundle.common_end > end + 1e-9:
            raise ValueError(f"Common interval exceeds the valid window of {video.media.path}.")
        if video.media.is_vfr:
            raise ValueError(f"VFR input is not allowed: {video.media.path}")


def validate_outputs(
    alignment_path: str | Path,
    *,
    videos: bool = True,
    timecodes_path: str | Path | None = None,
    quick: bool = False,
) -> ValidationSummary:
    bundle = AlignmentBundle.load(alignment_path)
    validate_bundle(bundle)
    validated_videos = 0
    if videos and bundle.render.get("synchronized_videos"):
        measured = validate_rendered_outputs(bundle, quick=quick)
        validated_videos = len(measured)
    timecodes_validated = False
    if timecodes_path is not None:
        validate_timecodes_tar(timecodes_path, bundle)
        timecodes_validated = True
    return ValidationSummary(
        alignment_path=str(Path(alignment_path).resolve()),
        video_count=len(bundle.videos),
        frame_count=bundle.frame_count,
        videos_validated=validated_videos,
        timecodes_validated=timecodes_validated,
    )
