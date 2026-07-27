from __future__ import annotations

import io
import json
import math
import re
import tarfile
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .models import AlignmentBundle, VideoAlignment


class TimecodeError(RuntimeError):
    pass


def _natural_key(value: str) -> tuple[tuple[int, int | str], ...]:
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part.casefold())
        for part in re.split(r"(\d+)", value)
        if part
    )


def _timecode_videos(bundle: AlignmentBundle) -> list[VideoAlignment]:
    return sorted(bundle.videos, key=lambda video: _natural_key(video.timecode_key))


def frame_directory_width(frame_count: int) -> int:
    if frame_count <= 0:
        raise ValueError("frame_count must be positive.")
    return max(6, len(str(frame_count - 1)))


def frame_positions(
    bundle: AlignmentBundle,
    start: int,
    stop: int,
) -> np.ndarray:
    if not (0 <= start <= stop <= bundle.frame_count):
        raise ValueError("Invalid output frame range.")
    indices = np.arange(start, stop, dtype=np.float64)
    reference_times = np.float64(bundle.common_start) + indices / np.float64(bundle.output_fps)
    columns = []
    for video in _timecode_videos(bundle):
        source_positions = np.asarray(
            video.mapping.source_frame(reference_times, video.media.fps),
            dtype=np.float64,
        )
        # timecode coordinates are local to the rendered clip. Preserve the
        # fractional mapping at the cut point while removing the whole-frame
        # offset from the original source video.
        first_source_position = np.float64(video.mapping.source_frame(bundle.common_start, video.media.fps))
        local_origin = np.floor(first_source_position)
        columns.append(source_positions - local_origin)
    if not columns:
        return np.empty((stop - start, 0), dtype=np.float64)
    return np.column_stack(columns).astype(np.float64, copy=False)


def _tar_mode(path: Path, compression: str) -> str:
    if compression == "none":
        return "w"
    if compression == "gz":
        return "w:gz"
    raise ValueError(f"Unsupported TAR compression: {compression}")


def write_timecodes_tar(
    bundle: AlignmentBundle,
    output_path: str | Path,
    *,
    compression: str = "none",
    chunk_size: int = 8192,
    progress: Callable[[int, int], None] | None = None,
) -> Path:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    target = Path(output_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    temporary.unlink(missing_ok=True)
    width = frame_directory_width(bundle.frame_count)
    keys = [video.timecode_key for video in _timecode_videos(bundle)]
    if len({key.casefold() for key in keys}) != len(keys):
        raise TimecodeError("Timecode keys are not unique.")

    try:
        with tarfile.open(
            temporary,
            mode=_tar_mode(target, compression),
            format=tarfile.USTAR_FORMAT,
        ) as archive:
            for start in range(0, bundle.frame_count, chunk_size):
                stop = min(bundle.frame_count, start + chunk_size)
                positions = frame_positions(bundle, start, stop)
                for row_index, frame_index in enumerate(range(start, stop)):
                    payload = {
                        key: float(positions[row_index, column_index])
                        for column_index, key in enumerate(keys)
                    }
                    encoded = (
                        json.dumps(
                            payload,
                            ensure_ascii=False,
                            indent=2,
                            allow_nan=False,
                        ).encode("utf-8")
                        + b"\n"
                    )
                    name = f"frame{frame_index:0{width}d}/timecode.json"
                    info = tarfile.TarInfo(name)
                    info.size = len(encoded)
                    info.mtime = 0
                    info.mode = 0o644
                    info.uid = 0
                    info.gid = 0
                    archive.addfile(info, io.BytesIO(encoded))
                if progress is not None:
                    progress(stop, bundle.frame_count)
        validate_timecodes_tar(temporary, bundle)
        temporary.replace(target)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return target


def validate_timecodes_tar(path: str | Path, bundle: AlignmentBundle) -> None:
    target = Path(path)
    width = frame_directory_width(bundle.frame_count)
    expected_keys = [video.timecode_key for video in _timecode_videos(bundle)]
    sample_indices = {0, bundle.frame_count // 2, bundle.frame_count - 1}
    expected_samples = {index: frame_positions(bundle, index, index + 1)[0] for index in sample_indices}
    count = 0
    with tarfile.open(target, mode="r:*") as archive:
        for index, member in enumerate(archive):
            expected_name = f"frame{index:0{width}d}/timecode.json"
            if member.name != expected_name:
                raise TimecodeError(
                    f"Unexpected TAR member at index {index}: {member.name!r}; expected {expected_name!r}."
                )
            stream = archive.extractfile(member)
            if stream is None:
                raise TimecodeError(f"TAR member cannot be read: {member.name}")
            payload = json.loads(stream.read())
            if list(payload) != expected_keys:
                raise TimecodeError(f"Unstable or incorrect video keys in {member.name}.")
            for column_index, value in enumerate(payload.values()):
                if type(value) not in (int, float) or not math.isfinite(float(value)):
                    raise TimecodeError(f"Non-finite numeric timecode in {member.name}.")
                # CPython JSON uses the shortest representation that round-trips binary64.
                if float(json.loads(json.dumps(float(value)))) != float(value):
                    raise TimecodeError(f"Timecode failed binary64 JSON round-trip in {member.name}.")
                if index in expected_samples and not math.isclose(
                    float(value),
                    float(expected_samples[index][column_index]),
                    rel_tol=0.0,
                    abs_tol=1e-9,
                ):
                    key = expected_keys[column_index]
                    raise TimecodeError(
                        f"Timecode mapping mismatch for {key!r} in {member.name}: "
                        f"{value!r} != {expected_samples[index][column_index]!r}."
                    )
            count += 1
    if count != bundle.frame_count:
        raise TimecodeError(f"TAR has {count} frames; expected {bundle.frame_count}.")
