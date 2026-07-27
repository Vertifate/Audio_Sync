from __future__ import annotations

import pytest
from scipy.io import wavfile

from audio_sync.cli import _resolve_run_layout, build_parser, main
from audio_sync.config import RenderConfig


def test_parser_exposes_planned_workflow_commands():
    parser = build_parser()
    help_text = parser.format_help()
    for command in ("analyze", "render", "timecodes", "run", "validate"):
        assert command in help_text


def test_run_root_directory_layout(tmp_path):
    parser = build_parser()
    args = parser.parse_args(["run", str(tmp_path)])
    input_dir, output_dir = _resolve_run_layout(args)

    assert input_dir == tmp_path.resolve() / "input"
    assert output_dir == tmp_path.resolve()
    assert args.input_dir is None
    assert args.output_dir is None


def test_frame_selection_cli_options():
    parser = build_parser()
    args = parser.parse_args(["run", "/data/project", "--start-frame", "1500", "--end-frame", "4500"])
    assert args.start_frame == 1500
    assert args.end_frame == 4500
    assert args.center_frames is None

    centered = parser.parse_args(
        [
            "timecodes",
            "--alignment-json",
            "/data/project/alignment_results.json",
            "--center-frames",
            "3000",
        ]
    )
    assert centered.center_frames == 3000


def test_full_gpu_cli_options():
    parser = build_parser()
    args = parser.parse_args(
        [
            "run",
            "/data/project",
            "--video-codec",
            "h264_nvenc",
            "--full-gpu",
            "--gpu-devices",
            "0,1",
            "--render-workers",
            "4",
        ]
    )
    assert args.full_gpu is True
    assert args.gpu_devices == (0, 1)
    assert args.render_workers == 4


def test_quick_validation_cli_options():
    parser = build_parser()
    run_args = parser.parse_args(["run", "/data/project", "--quick-validation"])
    validate_args = parser.parse_args(
        [
            "validate",
            "--alignment-json",
            "/data/project/alignment_results.json",
            "--quick-validation",
        ]
    )

    assert run_args.quick_validation is True
    assert validate_args.quick is True


def test_frame_selection_config_rejects_conflicts():
    with pytest.raises(ValueError, match="cannot be combined"):
        RenderConfig(start_frame=10, center_frames=20).validate()
    with pytest.raises(ValueError, match="greater"):
        RenderConfig(start_frame=20, end_frame=10).validate()
    with pytest.raises(ValueError, match="requires an NVIDIA NVENC"):
        RenderConfig(full_gpu=True).validate()
    with pytest.raises(ValueError, match="duplicates"):
        RenderConfig(
            video_codec="h264_nvenc",
            full_gpu=True,
            gpu_devices=(0, 0),
        ).validate()


def test_generate_chirp_command(tmp_path):
    output = tmp_path / "chirp.wav"
    result = main(
        [
            "generate-chirp",
            "--output",
            str(output),
            "--chirp-duration",
            "0.05",
            "--sample-rate",
            "16000",
            "--start-frequency",
            "800",
            "--end-frequency",
            "3000",
            "--silence",
            "0.1",
            "--repetitions",
            "2",
        ]
    )
    sample_rate, audio = wavfile.read(output)
    assert result == 0
    assert sample_rate == 16_000
    assert audio.size == int((0.05 + 0.1) * 16_000) * 2


def test_command_errors_return_nonzero(tmp_path):
    result = main(
        [
            "analyze",
            "--input-dir",
            str(tmp_path / "missing"),
            "--output-dir",
            str(tmp_path / "output"),
        ]
    )
    assert result == 2
