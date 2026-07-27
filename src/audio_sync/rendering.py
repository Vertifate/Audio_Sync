from __future__ import annotations

import json
import math
import subprocess
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

from .cache import stable_digest
from .config import RenderConfig
from .media import MediaError, require_ffmpeg
from .models import AlignmentBundle, VideoAlignment


class RenderError(RuntimeError):
    pass


@dataclass(frozen=True)
class RenderedMedia:
    path: str
    fps: float
    frame_count: int
    duration: float
    start_time: float
    has_audio: bool = False
    audio_duration: float | None = None
    audio_start_time: float | None = None


def available_video_encoders() -> set[str]:
    ffmpeg, _ = require_ffmpeg()
    completed = subprocess.run(
        [ffmpeg, "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RenderError(f"Could not query FFmpeg encoders: {completed.stderr.strip()}")
    result = set()
    for line in completed.stdout.splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[0].startswith("V"):
            result.add(fields[1])
    return result


def _atempo_filters(factor: float) -> list[str]:
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError("Audio tempo factor must be positive and finite.")
    filters: list[str] = []
    remaining = float(factor)
    while remaining < 0.5:
        filters.append("atempo=0.5")
        remaining /= 0.5
    while remaining > 2.0:
        filters.append("atempo=2.0")
        remaining /= 2.0
    filters.append(f"atempo={remaining!r}")
    return filters


def _filter_graph(
    video: VideoAlignment,
    bundle: AlignmentBundle,
    keep_audio: bool,
    *,
    input_seek: float = 0.0,
) -> str:
    mapping = video.mapping
    source_start = float(mapping.to_source(bundle.common_start)) - input_seek
    source_end = float(mapping.to_source(bundle.common_end)) - input_seek
    output_duration = bundle.frame_count / bundle.output_fps
    video_filters = [
        "setpts=PTS-STARTPTS",
        f"trim=start={source_start!r}:end={source_end!r}",
        f"setpts=(PTS-STARTPTS)*{mapping.drift_scale!r}",
        f"fps=fps={bundle.output_fps!r}:start_time=0:round=near",
        f"trim=end_frame={bundle.frame_count}",
        f"setpts=N/({bundle.output_fps!r}*TB)",
    ]
    graph = f"[0:{video.media.video_stream_index}]{','.join(video_filters)}[v]"
    if keep_audio:
        audio_to_video_offset = video.media.audio_start_time - video.media.start_time
        audio_filters = [
            f"asetpts=PTS-STARTPTS+{audio_to_video_offset!r}/TB",
            "aresample=async=1:first_pts=0",
            f"atrim=start={source_start!r}:end={source_end!r}",
            "asetpts=PTS-STARTPTS",
            *_atempo_filters(1.0 / mapping.drift_scale),
            f"apad=whole_dur={output_duration!r}",
            f"atrim=duration={output_duration!r}",
            "asetpts=PTS-STARTPTS",
        ]
        graph += f";[0:{video.media.audio_stream_index}]{','.join(audio_filters)}[a]"
    return graph


def _video_encoding_arguments(config: RenderConfig, gpu_device: int | None) -> list[str]:
    arguments = ["-c:v", config.video_codec, "-preset", config.preset]
    if config.video_codec.endswith("_nvenc"):
        if gpu_device is not None:
            arguments.extend(["-gpu", str(gpu_device)])
        arguments.extend(
            [
                "-rc:v",
                "vbr",
                "-cq:v",
                str(config.crf),
                "-spatial-aq",
                "1",
            ]
        )
    elif config.video_codec.endswith("_qsv"):
        arguments.extend(["-global_quality", str(config.crf)])
    elif config.video_codec in {"libx264", "libx265"}:
        arguments.extend(["-crf", str(config.crf)])
    else:
        arguments.extend(["-q:v", str(config.crf)])
    if not config.full_gpu:
        arguments.extend(["-pix_fmt", config.pixel_format])
    return arguments


def _render_one(
    video: VideoAlignment,
    bundle: AlignmentBundle,
    output_dir: Path,
    config: RenderConfig,
    *,
    reuse_existing: bool,
    gpu_device: int | None,
) -> Path:
    ffmpeg, _ = require_ffmpeg()
    output = output_dir / video.output_name
    if reuse_existing and output.is_file():
        try:
            _validate_one(probe_rendered(output), bundle, require_audio=config.keep_audio)
            return output
        except RenderError:
            pass
    if output.exists() and not config.overwrite:
        raise RenderError(f"Output already exists and overwrite is disabled: {output}")
    temporary = output.with_name(f".{output.stem}.tmp{output.suffix}")
    absolute_source_start = float(video.mapping.to_source(bundle.common_start))
    input_seek = (
        max(0.0, absolute_source_start - 2.0)
        if bundle.frame_selection and absolute_source_start > 2.0
        else 0.0
    )
    graph = _filter_graph(video, bundle, config.keep_audio, input_seek=input_seek)
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-stats",
        "-nostdin",
        "-y",
    ]
    if input_seek > 0.0:
        command.extend(["-ss", repr(input_seek)])
    if config.full_gpu:
        if gpu_device is None:
            raise RenderError("A CUDA device must be assigned for full-GPU rendering.")
        command.extend(
            [
                "-threads",
                str(config.ffmpeg_threads),
                "-extra_hw_frames",
                "8",
                "-hwaccel",
                "cuda",
                "-hwaccel_device",
                str(gpu_device),
                "-hwaccel_output_format",
                "cuda",
            ]
        )
    command.extend(
        [
            "-i",
            video.media.path,
            "-filter_complex",
            graph,
            "-map",
            "[v]",
        ]
    )
    if config.keep_audio:
        command.extend(["-map", "[a]", "-c:a", config.audio_codec, "-b:a", config.audio_bitrate])
    else:
        command.append("-an")
    command.extend(_video_encoding_arguments(config, gpu_device))
    command.extend(
        [
            "-threads",
            str(config.ffmpeg_threads),
            "-movflags",
            "+faststart",
            "-metadata",
            f"audio_sync_source={Path(video.media.path).name}",
            str(temporary),
        ]
    )
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        temporary.unlink(missing_ok=True)
        raise RenderError(f"FFmpeg rendering failed for {video.media.path}:\n{completed.stderr.strip()}")
    try:
        measured = probe_rendered(temporary)
        _validate_one(measured, bundle, require_audio=config.keep_audio)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    temporary.replace(output)
    return output


def _render_with_fallback(
    video: VideoAlignment,
    bundle: AlignmentBundle,
    output_dir: Path,
    config: RenderConfig,
    *,
    reuse_existing: bool,
    cached_codec: str | None,
    gpu_device: int | None,
) -> tuple[Path, str]:
    try:
        path = _render_one(
            video,
            bundle,
            output_dir,
            config,
            reuse_existing=reuse_existing,
            gpu_device=gpu_device,
        )
        return path, cached_codec if reuse_existing and cached_codec else config.video_codec
    except RenderError:
        if not config.fallback_to_cpu or config.video_codec == "libx264":
            raise
        cpu_config = replace(
            config,
            video_codec="libx264",
            preset="medium",
            full_gpu=False,
            gpu_devices=(),
        )
        return (
            _render_one(
                video,
                bundle,
                output_dir,
                cpu_config,
                reuse_existing=False,
                gpu_device=None,
            ),
            "libx264",
        )


def probe_rendered(path: str | Path, *, count_frames: bool = True) -> RenderedMedia:
    _, ffprobe = require_ffmpeg()
    command = [ffprobe, "-v", "error"]
    if count_frames:
        command.append("-count_frames")
    command.extend(
        [
            "-show_entries",
            "stream=codec_type,avg_frame_rate,nb_read_frames,nb_frames,duration,start_time",
            "-of",
            "json",
            str(path),
        ]
    )
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RenderError(f"ffprobe validation failed for {path}: {completed.stderr.strip()}")
    try:
        streams = json.loads(completed.stdout)["streams"]
        stream = next(item for item in streams if item.get("codec_type") == "video")
        audio = next((item for item in streams if item.get("codec_type") == "audio"), None)
        numerator, denominator = str(stream["avg_frame_rate"]).split("/", 1)
        fps = float(numerator) / float(denominator)
        count_value = stream.get("nb_frames")
        if count_frames:
            count_value = stream.get("nb_read_frames") or count_value
        frame_count = int(count_value)
        duration = float(stream["duration"])
        start_time = float(stream.get("start_time") or 0.0)
    except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError) as exc:
        raise RenderError(f"Invalid rendered metadata for {path}: {exc}") from exc
    audio_duration = float(audio["duration"]) if audio and audio.get("duration") else None
    audio_start_time = float(audio.get("start_time") or 0.0) if audio is not None else None
    return RenderedMedia(
        str(Path(path).resolve()),
        fps,
        frame_count,
        duration,
        start_time,
        has_audio=audio is not None,
        audio_duration=audio_duration,
        audio_start_time=audio_start_time,
    )


def _validate_one(
    media: RenderedMedia,
    bundle: AlignmentBundle,
    *,
    require_audio: bool = False,
) -> None:
    frame_tolerance = 1.0 / bundle.output_fps
    expected_duration = bundle.frame_count / bundle.output_fps
    if abs(media.start_time) > max(1e-6, frame_tolerance / 100.0):
        raise RenderError(f"Rendered video does not start at PTS 0: {media.path} ({media.start_time}).")
    if not math.isclose(media.fps, bundle.output_fps, rel_tol=1e-7, abs_tol=1e-7):
        raise RenderError(f"Rendered FPS mismatch for {media.path}: {media.fps} != {bundle.output_fps}.")
    if media.frame_count != bundle.frame_count:
        raise RenderError(
            f"Rendered frame count mismatch for {media.path}: {media.frame_count} != {bundle.frame_count}."
        )
    if abs(media.duration - expected_duration) > frame_tolerance + 1e-6:
        raise RenderError(
            f"Rendered duration mismatch for {media.path}: {media.duration} != {expected_duration}."
        )
    if require_audio:
        if not media.has_audio:
            raise RenderError(f"Rendered output is missing synchronized audio: {media.path}.")
        if media.audio_start_time is None or abs(media.audio_start_time) > frame_tolerance:
            raise RenderError(f"Rendered audio does not start at PTS 0: {media.path}.")
        if media.audio_duration is None or abs(media.audio_duration - expected_duration) > frame_tolerance:
            raise RenderError(
                f"Rendered audio duration mismatch for {media.path}: "
                f"{media.audio_duration} != {expected_duration}."
            )


def render_videos(
    bundle: AlignmentBundle,
    output_dir: str | Path,
    config: RenderConfig,
    *,
    progress: Callable[[Path, int, int], None] | None = None,
) -> list[Path]:
    config.validate()
    requested_config = config
    encoders = available_video_encoders()
    if config.video_codec not in encoders:
        if not config.fallback_to_cpu:
            raise RenderError(f"Requested FFmpeg video encoder is unavailable: {config.video_codec}")
        config = replace(
            config,
            video_codec="libx264",
            preset="medium",
            full_gpu=False,
            gpu_devices=(),
        )
    if config.output_fps is not None and not math.isclose(
        config.output_fps, bundle.output_fps, rel_tol=0.0, abs_tol=1e-12
    ):
        if bundle.frame_selection:
            raise RenderError(
                "Cannot change output FPS on an already selected frame range. "
                "Restore the full range or re-run analyze first."
            )
        duration = bundle.common_end - bundle.common_start
        bundle.output_fps = float(config.output_fps)
        bundle.frame_count = int(math.floor(duration * bundle.output_fps + 1e-9))
        bundle.render = {}
        if bundle.frame_count <= 0:
            raise RenderError("The common interval is shorter than one output frame.")
    bundle.select_frames(
        start_frame=config.start_frame,
        end_frame=config.end_frame,
        center_frames=config.center_frames,
    )
    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / ".audio-sync-render-cache.json"
    try:
        with manifest_path.open("r", encoding="utf-8") as stream:
            previous_manifest = json.load(stream)
    except (FileNotFoundError, OSError, ValueError, TypeError):
        previous_manifest = {}
    previous_entries = previous_manifest.get("entries") or {}
    gpu_assignments = {
        video.media.path: (
            config.gpu_devices[index % len(config.gpu_devices)]
            if config.video_codec.endswith("_nvenc") and config.gpu_devices
            else None
        )
        for index, video in enumerate(bundle.videos)
    }
    render_keys = {
        video.media.path: stable_digest(
            {
                "schema": 1,
                "source": video.media.identity,
                "mapping": {
                    "drift_scale": video.mapping.drift_scale,
                    "offset_seconds": video.mapping.offset_seconds,
                },
                "common_interval": [bundle.common_start, bundle.common_end],
                "output_fps": bundle.output_fps,
                "frame_count": bundle.frame_count,
                "gpu_device": gpu_assignments[video.media.path],
                "encoding": config.to_dict(),
            }
        )
        for video in bundle.videos
    }
    results: dict[str, tuple[Path, str]] = {}
    completed_count = 0
    try:
        with ThreadPoolExecutor(max_workers=config.workers) as pool:
            futures = {
                pool.submit(
                    _render_with_fallback,
                    video,
                    bundle,
                    root,
                    config,
                    reuse_existing=(
                        isinstance(previous_entries.get(video.media.path), dict)
                        and previous_entries[video.media.path].get("key") == render_keys[video.media.path]
                    ),
                    cached_codec=(
                        previous_entries.get(video.media.path, {}).get("codec")
                        if isinstance(previous_entries.get(video.media.path), dict)
                        else None
                    ),
                    gpu_device=gpu_assignments[video.media.path],
                ): video.media.path
                for video in bundle.videos
            }
            for future in as_completed(futures):
                source = futures[future]
                results[source] = future.result()
                completed_count += 1
                if progress is not None:
                    progress(
                        results[source][0],
                        completed_count,
                        len(bundle.videos),
                    )
    except MediaError as exc:
        raise RenderError(str(exc)) from exc
    ordered = [results[video.media.path][0] for video in bundle.videos]
    actual_video_codecs = {video.media.path: results[video.media.path][1] for video in bundle.videos}
    # Every newly rendered temporary file was already fully decoded and validated
    # by _render_one. This aggregate pass only needs fast container metadata.
    validate_rendered_outputs(bundle, ordered, require_audio=config.keep_audio, quick=True)
    temporary_manifest = manifest_path.with_name(f".{manifest_path.name}.tmp")
    with temporary_manifest.open("w", encoding="utf-8") as stream:
        json.dump(
            {
                "schema": 2,
                "entries": {
                    source: {
                        "key": render_keys[source],
                        "codec": actual_video_codecs[source],
                    }
                    for source in render_keys
                },
            },
            stream,
            sort_keys=True,
        )
    temporary_manifest.replace(manifest_path)
    bundle.render = {
        "encoding": requested_config.to_dict(),
        "effective_encoding": config.to_dict(),
        "actual_video_codecs": actual_video_codecs,
        "synchronized_videos": [str(path) for path in ordered],
    }
    return ordered


def validate_rendered_outputs(
    bundle: AlignmentBundle,
    paths: list[str | Path] | None = None,
    *,
    require_audio: bool | None = None,
    quick: bool = False,
) -> list[RenderedMedia]:
    if paths is None:
        paths = bundle.render.get("synchronized_videos") or []
    if len(paths) != len(bundle.videos):
        raise RenderError(f"Expected {len(bundle.videos)} synchronized videos, found {len(paths)} paths.")
    worker_count = min(4, len(paths))
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        probe = partial(probe_rendered, count_frames=not quick)
        measured = list(pool.map(probe, paths))
    if require_audio is None:
        require_audio = bool((bundle.render.get("encoding") or {}).get("keep_audio", False))
    for item in measured:
        _validate_one(item, bundle, require_audio=require_audio)
    counts = {item.frame_count for item in measured}
    fps_values = {round(item.fps, 12) for item in measured}
    if len(counts) != 1 or len(fps_values) != 1:
        raise RenderError("Synchronized video outputs do not have identical FPS/frame counts.")

    # Sample the inverse model at the first, middle, and last output frames.
    sample_indices = sorted({0, bundle.frame_count // 2, bundle.frame_count - 1})
    for video in bundle.videos:
        for frame_index in sample_indices:
            reference_time = bundle.common_start + frame_index / bundle.output_fps
            source_time = float(video.mapping.to_source(reference_time))
            if source_time < -1e-9 or source_time >= video.media.duration + 1e-9:
                raise RenderError(
                    f"Inverse mapping falls outside {video.media.path} at output frame {frame_index}."
                )
            round_trip = float(video.mapping.to_reference(source_time))
            if not math.isclose(round_trip, reference_time, rel_tol=1e-12, abs_tol=1e-12):
                raise RenderError(f"Time-model round trip failed for {video.media.path}.")
    return measured
