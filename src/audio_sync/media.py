from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np

from .cache import StageCache
from .config import VIDEO_EXTENSIONS
from .models import MediaInfo


class MediaError(RuntimeError):
    pass


_LEADING_VIDEO_NUMBER = re.compile(r"^(?P<number>\d{3})(?!\d)")
_FFMPEG_DIRECTORY_ENV = "AUDIO_SYNC_FFMPEG_DIR"


def require_ffmpeg() -> tuple[str, str]:
    configured_directory = os.environ.get(_FFMPEG_DIRECTORY_ENV)
    if configured_directory:
        directory = Path(configured_directory).expanduser().resolve()
        ffmpeg_path = directory / "ffmpeg"
        ffprobe_path = directory / "ffprobe"
        missing = [
            path.name
            for path in (ffmpeg_path, ffprobe_path)
            if not path.is_file() or not os.access(path, os.X_OK)
        ]
        if missing:
            raise MediaError(
                f"{_FFMPEG_DIRECTORY_ENV} must contain executable ffmpeg and ffprobe binaries; "
                f"missing or not executable: {', '.join(missing)}."
            )
        return str(ffmpeg_path), str(ffprobe_path)

    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise MediaError(
            "FFmpeg and ffprobe must both be available on PATH, or set "
            f"{_FFMPEG_DIRECTORY_ENV} to their installation directory."
        )
    return ffmpeg, ffprobe


def discover_videos(
    input_dir: str | Path,
    *,
    recursive: bool = False,
    extensions: Iterable[str] = VIDEO_EXTENSIONS,
) -> list[Path]:
    root = Path(input_dir).expanduser().resolve()
    if not root.is_dir():
        raise MediaError(f"Input directory does not exist: {root}")
    if not os.access(root, os.R_OK):
        raise MediaError(f"Input directory is not readable: {root}")
    allowed = {extension.lower() for extension in extensions}
    candidates = root.rglob("*") if recursive else root.iterdir()
    files = sorted(
        (path for path in candidates if path.is_file() and path.suffix.lower() in allowed),
        key=lambda path: path.relative_to(root).as_posix().casefold(),
    )
    if len(files) < 2:
        raise MediaError(f"At least two supported videos are required; found {len(files)} in {root}.")
    return files


def parse_rate(value: str | int | float | None, name: str) -> float:
    try:
        rate = float(Fraction(str(value)))
    except (ValueError, ZeroDivisionError):
        raise MediaError(f"Invalid {name}: {value!r}") from None
    if not math.isfinite(rate) or rate <= 0:
        raise MediaError(f"Invalid {name}: {value!r}")
    return rate


def _stream_duration(stream: dict, payload: dict) -> float:
    candidates = (
        stream.get("duration"),
        payload.get("format", {}).get("duration"),
    )
    for value in candidates:
        try:
            duration = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(duration) and duration > 0:
            return duration
    raise MediaError("Media duration is missing or invalid.")


def _rotation(stream: dict) -> int:
    tags = stream.get("tags") or {}
    if "rotate" in tags:
        try:
            return int(float(tags["rotate"])) % 360
        except (TypeError, ValueError):
            pass
    for side_data in stream.get("side_data_list") or []:
        if "rotation" in side_data:
            try:
                return int(float(side_data["rotation"])) % 360
            except (TypeError, ValueError):
                pass
    return 0


def _packet_timing_is_vfr(
    path: Path,
    stream_index: int,
    expected_fps: float,
    time_base_seconds: float,
) -> tuple[bool, int]:
    """Inspect all video packet timestamps without decoding video pixels."""
    _, ffprobe = require_ffmpeg()
    command = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        str(stream_index),
        "-show_entries",
        "packet=dts_time",
        "-of",
        "csv=p=0",
        str(path),
    ]
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert process.stdout is not None
    previous: float | None = None
    count = 0
    variable = False
    expected_interval = 1.0 / expected_fps
    tolerance = max(time_base_seconds * 2.1, expected_interval * 1e-4, 1e-7)
    for line in process.stdout:
        token = line.strip().split(",", 1)[0]
        try:
            timestamp = float(token)
        except ValueError:
            continue
        if not math.isfinite(timestamp):
            continue
        if previous is not None:
            interval = timestamp - previous
            if interval <= 0 or abs(interval - expected_interval) > tolerance:
                variable = True
        previous = timestamp
        count += 1
    stderr = process.stderr.read() if process.stderr is not None else ""
    return_code = process.wait()
    if return_code != 0:
        raise MediaError(f"ffprobe packet timing scan failed for {path}: {stderr.strip()}")
    if count < 2:
        raise MediaError(f"Cannot establish a reliable CFR frame index for {path}.")
    return variable, count


def _probe_uncached(path: Path) -> MediaInfo:
    _, ffprobe = require_ffmpeg()
    command = [
        ffprobe,
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        raise MediaError(f"ffprobe failed for {path}: {completed.stderr.strip()}")
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise MediaError(f"ffprobe returned invalid JSON for {path}: {exc}") from exc

    streams = payload.get("streams") or []
    video = next((item for item in streams if item.get("codec_type") == "video"), None)
    audio = next((item for item in streams if item.get("codec_type") == "audio"), None)
    if video is None or audio is None:
        missing = (
            "video and audio" if video is None and audio is None else ("video" if video is None else "audio")
        )
        raise MediaError(f"{path} has no usable {missing} stream.")

    average_fps = parse_rate(video.get("avg_frame_rate"), "average frame rate")
    nominal_value = video.get("r_frame_rate") or video.get("avg_frame_rate")
    nominal_fps = parse_rate(nominal_value, "nominal frame rate")

    time_base = str(video.get("time_base") or "")
    time_base_seconds = parse_rate(time_base, "video time base")
    duration = _stream_duration(video, payload)
    sample_rate = int(parse_rate(audio.get("sample_rate"), "audio sample rate"))
    stat = path.stat()
    frame_count_value = video.get("nb_frames")
    frame_count = int(frame_count_value) if str(frame_count_value or "").isdigit() else None
    is_vfr, scanned_frame_count = _packet_timing_is_vfr(
        path,
        int(video.get("index", 0)),
        nominal_fps,
        time_base_seconds,
    )
    frame_count = frame_count or scanned_frame_count
    fps = average_fps if is_vfr else nominal_fps
    start_time_value = video.get("start_time", payload.get("format", {}).get("start_time", 0.0))
    audio_start_time_value = audio.get("start_time", payload.get("format", {}).get("start_time", 0.0))
    try:
        start_time = float(start_time_value or 0.0)
    except (TypeError, ValueError):
        start_time = 0.0
    try:
        audio_start_time = float(audio_start_time_value or 0.0)
    except (TypeError, ValueError):
        audio_start_time = 0.0

    return MediaInfo(
        path=str(path.resolve()),
        size=stat.st_size,
        modified_ns=stat.st_mtime_ns,
        duration=duration,
        fps=fps,
        time_base=time_base,
        width=int(video.get("width") or 0),
        height=int(video.get("height") or 0),
        video_codec=str(video.get("codec_name") or "unknown"),
        audio_codec=str(audio.get("codec_name") or "unknown"),
        audio_sample_rate=sample_rate,
        video_stream_index=int(video.get("index", 0)),
        audio_stream_index=int(audio.get("index", 0)),
        start_time=start_time,
        audio_start_time=audio_start_time,
        frame_count=frame_count,
        is_vfr=is_vfr,
        rotation=_rotation(video),
    )


def probe_media(path: str | Path, cache: StageCache | None = None, force: bool = False) -> MediaInfo:
    resolved = Path(path).expanduser().resolve()
    try:
        stat = resolved.stat()
    except OSError as exc:
        raise MediaError(f"Cannot read input file {resolved}: {exc}") from exc
    identity = {"path": str(resolved), "size": stat.st_size, "modified_ns": stat.st_mtime_ns}
    cache = cache or StageCache(None)
    key = cache.key("metadata", identity, {"probe_schema": 4})
    if not force:
        cached = cache.load_json("metadata", key)
        if cached is not None:
            return MediaInfo.from_dict(cached)
    result = _probe_uncached(resolved)
    cache.save_json("metadata", key, result.to_dict())
    return result


def probe_many(
    paths: Iterable[str | Path],
    *,
    cache: StageCache | None = None,
    force: bool = False,
    workers: int = 1,
) -> list[MediaInfo]:
    ordered = list(paths)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(pool.map(lambda item: probe_media(item, cache, force), ordered))
    vfr = [item.path for item in results if item.is_vfr]
    if vfr:
        formatted = "\n".join(f"  - {path}" for path in vfr)
        raise MediaError(
            "Variable-frame-rate input is not supported because exact source-frame indexing "
            f"cannot be guaranteed:\n{formatted}"
        )
    return results


def extract_audio_file(
    media: MediaInfo,
    sample_rate: int,
    output_path: str | Path,
    *,
    force: bool = False,
    timeout: float | None = None,
) -> Path:
    """Decode mono float64 PCM to an atomic raw file suitable for memory mapping."""
    ffmpeg, _ = require_ffmpeg()
    target = Path(output_path)
    if not force and target.is_file() and target.stat().st_size > 0:
        if target.stat().st_size % np.dtype("<f8").itemsize == 0:
            return target
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    temporary.unlink(missing_ok=True)
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-i",
        media.path,
        "-map",
        f"0:{media.audio_stream_index}",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_f64le",
        "-f",
        "f64le",
        str(temporary),
    ]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        temporary.unlink(missing_ok=True)
        raise MediaError(f"Timed out while decoding audio from {media.path}.") from exc
    if completed.returncode != 0:
        temporary.unlink(missing_ok=True)
        raise MediaError(f"FFmpeg audio extraction failed for {media.path}: {completed.stderr.strip()}")
    if temporary.stat().st_size == 0 or temporary.stat().st_size % 8:
        temporary.unlink(missing_ok=True)
        raise MediaError(f"Decoded float64 audio is empty or truncated for {media.path}.")
    temporary.replace(target)
    return target


def temporary_audio_path() -> Path:
    descriptor, value = tempfile.mkstemp(prefix="audio-sync-", suffix=".f64")
    os.close(descriptor)
    path = Path(value)
    path.unlink(missing_ok=True)
    return path


def output_identities(media: list[MediaInfo]) -> dict[str, tuple[str, str]]:
    """Create deterministic, case-insensitively unique video and timecode names."""
    result: dict[str, tuple[str, str]] = {}
    used_video: set[str] = set()
    used_key: set[str] = set()
    numbered_sources: dict[str, str] = {}
    for index, item in enumerate(media):
        original = Path(item.path)
        original_base = original.stem or f"camera{index + 1:02d}"
        number_match = _LEADING_VIDEO_NUMBER.match(original_base)
        if number_match:
            base = number_match.group("number")
            previous = numbered_sources.get(base)
            if previous is not None:
                raise MediaError(f"Duplicate three-digit video number {base!r}: {previous} and {item.path}")
            numbered_sources[base] = item.path
        else:
            base = original_base
        candidate = f"{base}.MOV"
        key = f"{base}.jpg"
        serial = 2
        while candidate.casefold() in used_video or key.casefold() in used_key:
            candidate = f"{base}_{serial}.MOV"
            key = f"{base}_{serial}.jpg"
            serial += 1
        used_video.add(candidate.casefold())
        used_key.add(key.casefold())
        result[item.path] = (candidate, key)
    return result
