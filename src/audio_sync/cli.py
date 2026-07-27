from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .alignment import AlignmentError, analyze
from .chirp import write_chirp_wav
from .config import AnalysisConfig, ChirpConfig, RenderConfig, conservative_workers
from .media import MediaError
from .models import AlignmentBundle
from .rendering import RenderError, render_videos
from .reporting import save_alignment_overview
from .timecodes import TimecodeError, write_timecodes_tar
from .validation import validate_outputs


def _chirp_config(args: argparse.Namespace) -> ChirpConfig:
    return ChirpConfig(
        duration=args.chirp_duration,
        start_frequency=args.start_frequency,
        end_frequency=args.end_frequency,
        sample_rate=args.sample_rate,
        threshold=args.detection_threshold,
        minimum_peak_distance=args.minimum_peak_distance,
        reference_audio=args.reference_chirp,
    )


def _analysis_config(args: argparse.Namespace, output_dir: Path) -> AnalysisConfig:
    return AnalysisConfig(
        chirp=_chirp_config(args),
        match_window=args.match_window,
        ransac_threshold=args.ransac_threshold,
        recursive=args.recursive,
        workers=args.workers,
        reference_video=args.reference_video,
        cache_dir=args.cache_dir or str(output_dir / ".cache"),
        force=args.force,
    )


def _render_config(args: argparse.Namespace) -> RenderConfig:
    return RenderConfig(
        output_fps=getattr(args, "output_fps", None),
        video_codec=args.video_codec,
        crf=args.crf,
        preset=args.preset,
        pixel_format=args.pixel_format,
        keep_audio=args.keep_audio,
        audio_codec=args.audio_codec,
        audio_bitrate=args.audio_bitrate,
        ffmpeg_threads=args.ffmpeg_threads,
        workers=args.render_workers,
        fallback_to_cpu=args.fallback_to_cpu,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        center_frames=args.center_frames,
        full_gpu=args.full_gpu,
        gpu_devices=args.gpu_devices,
    )


def _select_frames(bundle: AlignmentBundle, args: argparse.Namespace) -> tuple[int, int]:
    selected = bundle.select_frames(
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        center_frames=args.center_frames,
    )
    if bundle.frame_selection:
        print(
            f"[frames] selected [{selected[0]}, {selected[1]}) from "
            f"{bundle.frame_selection['full_frame_count']} synchronized frames; "
            f"output frames=0..{bundle.frame_count - 1}"
        )
    return selected


def _save_report(bundle: AlignmentBundle, output_path: Path, enabled: bool) -> None:
    if not enabled:
        return
    path = save_alignment_overview(bundle, output_path)
    print(f"[report] {path}")


def _analysis_progress(stage: str, done: int, total: int) -> None:
    print(f"[analyze:{stage}] {done}/{total}")


def _render_progress(path: Path, done: int, total: int) -> None:
    print(f"[render] {done}/{total}: {path.name}")


def _timecode_progress(done: int, total: int) -> None:
    print(f"[timecodes] {done}/{total}")


def _timecode_suffix(compression: str) -> str:
    return ".tar.gz" if compression == "gz" else ".tar"


def command_analyze(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir).expanduser().resolve()
    print("[analyze] probing media and detecting Chirp signals...")
    bundle = analyze(
        args.input_dir,
        output_dir,
        _analysis_config(args, output_dir),
        output_fps=args.output_fps,
        progress=_analysis_progress,
    )
    _save_report(
        bundle,
        output_dir / "reports" / "alignment_overview.png",
        not args.no_reports,
    )
    print(f"[analyze] reference: {Path(bundle.reference_video).name}")
    for video in bundle.videos:
        quality = video.quality
        print(
            f"  {Path(video.media.path).name}: scale={video.mapping.drift_scale:.12g}, "
            f"offset={video.mapping.offset_seconds:.12g}s, "
            f"inliers={quality.inlier_count if quality else 0}, "
            f"confidence={quality.confidence if quality else 'unknown'}"
        )
    print(f"[analyze] {output_dir / 'alignment_results.json'}")
    return 0


def command_render(args: argparse.Namespace) -> int:
    alignment_path = Path(args.alignment_json).expanduser().resolve()
    bundle = AlignmentBundle.load(alignment_path)
    output_dir = (
        Path(args.output_dir).expanduser().resolve() if args.output_dir else alignment_path.parent / "videos"
    )
    print(f"[render] rendering {len(bundle.videos)} synchronized videos...")
    paths = render_videos(
        bundle,
        output_dir,
        _render_config(args),
        progress=_render_progress,
    )
    bundle.save(alignment_path)
    for path in paths:
        print(f"  {path}")
    return 0


def command_timecodes(args: argparse.Namespace) -> int:
    alignment_path = Path(args.alignment_json).expanduser().resolve()
    bundle = AlignmentBundle.load(alignment_path)
    selection_requested = any(
        value is not None for value in (args.start_frame, args.end_frame, args.center_frames)
    )
    _select_frames(bundle, args)
    suffix = _timecode_suffix(args.compression)
    output = (
        Path(args.output).expanduser().resolve()
        if args.output
        else alignment_path.parent / f"timecode{suffix}"
    )
    print(f"[timecodes] writing {bundle.frame_count} frame records...")
    path = write_timecodes_tar(
        bundle,
        output,
        compression=args.compression,
        chunk_size=args.timecode_chunk_size,
        progress=_timecode_progress,
    )
    if selection_requested:
        bundle.save(alignment_path)
    print(f"[timecodes] {path}")
    return 0


def command_validate(args: argparse.Namespace) -> int:
    summary = validate_outputs(
        args.alignment_json,
        videos=not args.skip_videos,
        timecodes_path=args.timecodes,
        quick=args.quick,
    )
    print(
        f"[validate] OK: {summary.video_count} inputs, {summary.frame_count} frames, "
        f"{summary.videos_validated} rendered videos, "
        f"timecodes={'yes' if summary.timecodes_validated else 'not requested'}"
    )
    return 0


def _resolve_run_layout(args: argparse.Namespace) -> tuple[Path, Path]:
    if args.root_dir:
        if args.input_dir or args.output_dir:
            raise ValueError("Use either the root directory argument or --input-dir/--output-dir, not both.")
        output_dir = Path(args.root_dir).expanduser().resolve()
        input_dir = output_dir / "input"
    else:
        if not args.input_dir or not args.output_dir:
            raise ValueError("Provide a root directory, or provide both --input-dir and --output-dir.")
        input_dir = Path(args.input_dir).expanduser().resolve()
        output_dir = Path(args.output_dir).expanduser().resolve()
    return input_dir, output_dir


def command_run(args: argparse.Namespace) -> int:
    started = time.monotonic()
    input_dir, output_dir = _resolve_run_layout(args)
    print("[run] stage 1/4: analyze")
    bundle = analyze(
        input_dir,
        output_dir,
        _analysis_config(args, output_dir),
        output_fps=args.output_fps,
        progress=_analysis_progress,
    )
    _select_frames(bundle, args)
    _save_report(
        bundle,
        output_dir / "alignment_overview.png",
        not args.no_reports,
    )
    print("[run] stage 2/4: render")
    render_videos(
        bundle,
        output_dir / "videos",
        _render_config(args),
        progress=_render_progress,
    )
    alignment_path = output_dir / "alignment_results.json"
    bundle.save(alignment_path)
    print("[run] stage 3/4: timecodes")
    suffix = _timecode_suffix(args.compression)
    timecode_path = write_timecodes_tar(
        bundle,
        output_dir / f"timecode{suffix}",
        compression=args.compression,
        chunk_size=args.timecode_chunk_size,
        progress=_timecode_progress,
    )
    print("[run] stage 4/4: validate")
    validate_outputs(
        alignment_path,
        videos=True,
        timecodes_path=timecode_path,
        quick=args.quick_validation,
    )
    print(f"[run] complete in {time.monotonic() - started:.2f}s: {output_dir}")
    return 0


def command_generate_chirp(args: argparse.Namespace) -> int:
    config = _chirp_config(args)
    output = write_chirp_wav(
        args.output,
        config,
        silence_seconds=args.silence,
        repetitions=args.repetitions,
    )
    print(f"[chirp] {output.resolve()}")
    return 0


def _add_chirp_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--chirp-duration", type=float, default=0.3)
    parser.add_argument("--start-frequency", type=float, default=2_000.0)
    parser.add_argument("--end-frequency", type=float, default=6_000.0)
    parser.add_argument("--sample-rate", type=int, default=48_000)
    parser.add_argument("--detection-threshold", type=float, default=0.35)
    parser.add_argument("--minimum-peak-distance", type=float, default=1.0)
    parser.add_argument(
        "--reference-chirp",
        default=None,
        help="Use a reference Chirp WAV instead of synthesis.",
    )


def _add_analysis_options(
    parser: argparse.ArgumentParser,
    *,
    paths_required: bool = True,
) -> None:
    parser.add_argument("--input-dir", required=paths_required, default=None)
    parser.add_argument("--output-dir", required=paths_required, default=None)
    parser.add_argument("--reference-video", default=None)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--match-window", type=float, default=0.15)
    parser.add_argument("--ransac-threshold", type=float, default=0.02)
    parser.add_argument("--output-fps", type=float, default=None, help="Defaults to the reference video FPS.")
    parser.add_argument("--workers", type=int, default=conservative_workers())
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--force", action="store_true", help="Ignore reusable analysis caches.")
    parser.add_argument("--no-reports", action="store_true")
    _add_chirp_options(parser)


def _add_render_options(parser: argparse.ArgumentParser, include_fps: bool = False) -> None:
    if include_fps:
        parser.add_argument("--output-fps", type=float, default=None)
    parser.add_argument("--video-codec", default="libx264")
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--preset", default="medium")
    parser.add_argument("--pixel-format", default="yuv420p")
    parser.add_argument("--keep-audio", action="store_true")
    parser.add_argument("--audio-codec", default="aac")
    parser.add_argument("--audio-bitrate", default="192k")
    parser.add_argument("--ffmpeg-threads", type=int, default=2)
    parser.add_argument("--render-workers", type=int, default=1)
    _add_frame_options(parser)
    parser.add_argument(
        "--full-gpu",
        action="store_true",
        help="Keep decoded video frames on CUDA through synchronization and NVENC encoding.",
    )
    parser.add_argument(
        "--gpu-devices",
        type=_parse_gpu_devices,
        default=(0,),
        metavar="IDS",
        help="Comma-separated CUDA device indices assigned round-robin (default: 0).",
    )
    parser.add_argument(
        "--no-cpu-fallback",
        action="store_false",
        dest="fallback_to_cpu",
        help="Fail instead of retrying libx264 when a requested encoder cannot be used.",
    )


def _parse_gpu_devices(value: str) -> tuple[int, ...]:
    try:
        devices = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("GPU device IDs must be comma-separated integers.") from exc
    if not devices or any(device < 0 for device in devices):
        raise argparse.ArgumentTypeError("Provide at least one non-negative GPU device ID.")
    if len(set(devices)) != len(devices):
        raise argparse.ArgumentTypeError("GPU device IDs must not contain duplicates.")
    return devices


def _add_frame_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--start-frame",
        type=int,
        default=None,
        help=(
            "First synchronized frame to keep (zero-based, relative to the full common "
            "timeline). Defaults to 0."
        ),
    )
    parser.add_argument(
        "--end-frame",
        type=int,
        default=None,
        help=("Exclusive synchronized frame at which to stop. Defaults to the full frame count."),
    )
    parser.add_argument(
        "--center-frames",
        type=int,
        default=None,
        help=(
            "Keep this many frames centered on the full synchronized timeline; cannot be "
            "combined with --start-frame or --end-frame."
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="audio-sync",
        description="Drift-aware multi-camera synchronization using shared Chirp signals.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze_parser = subparsers.add_parser("analyze", help="Analyze inputs and write alignment_results.json.")
    _add_analysis_options(analyze_parser)
    analyze_parser.set_defaults(handler=command_analyze)

    render_parser = subparsers.add_parser("render", help="Render videos from existing alignment results.")
    render_parser.add_argument("--alignment-json", required=True)
    render_parser.add_argument("--output-dir", default=None)
    _add_render_options(render_parser, include_fps=True)
    render_parser.set_defaults(handler=command_render)

    timecode_parser = subparsers.add_parser(
        "timecodes", help="Stream per-frame timecodes into a TAR archive."
    )
    timecode_parser.add_argument("--alignment-json", required=True)
    timecode_parser.add_argument("--output", default=None)
    timecode_parser.add_argument("--compression", choices=("none", "gz"), default="none")
    timecode_parser.add_argument("--timecode-chunk-size", type=int, default=8192)
    _add_frame_options(timecode_parser)
    timecode_parser.set_defaults(handler=command_timecodes)

    run_parser = subparsers.add_parser("run", help="Analyze, render, archive timecodes, and validate.")
    run_parser.add_argument(
        "root_dir",
        nargs="?",
        help=(
            "Project root containing input/. Outputs are written to videos/, "
            "timecode.tar, alignment_results.json, and alignment_overview.png."
        ),
    )
    _add_analysis_options(run_parser, paths_required=False)
    _add_render_options(run_parser)
    run_parser.add_argument("--compression", choices=("none", "gz"), default="none")
    run_parser.add_argument("--timecode-chunk-size", type=int, default=8192)
    run_parser.add_argument(
        "--quick-validation",
        action="store_true",
        help=(
            "Validate all MOV container metadata and timecodes without fully decoding "
            "every rendered video a second time."
        ),
    )
    run_parser.set_defaults(handler=command_run)

    validate_parser = subparsers.add_parser("validate", help="Validate an alignment and generated outputs.")
    validate_parser.add_argument("--alignment-json", required=True)
    validate_parser.add_argument("--timecodes", default=None)
    validate_parser.add_argument("--skip-videos", action="store_true")
    validate_parser.add_argument(
        "--quick",
        "--quick-validation",
        action="store_true",
        help="Use container frame metadata instead of decoding every video.",
    )
    validate_parser.set_defaults(handler=command_validate)

    chirp_parser = subparsers.add_parser("generate-chirp", help="Generate a reusable Chirp WAV.")
    chirp_parser.add_argument("--output", default="sync_chirp.wav")
    chirp_parser.add_argument("--silence", type=float, default=10.0)
    chirp_parser.add_argument("--repetitions", type=int, default=1)
    _add_chirp_options(chirp_parser)
    chirp_parser.set_defaults(handler=command_generate_chirp)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (AlignmentError, MediaError, RenderError, TimecodeError, ValueError, OSError) as exc:
        print(f"audio-sync: error: {exc}", file=sys.stderr)
        return 2
