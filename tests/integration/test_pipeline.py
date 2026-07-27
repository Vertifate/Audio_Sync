from __future__ import annotations

import json
import shutil
import subprocess
import tarfile
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from audio_sync.alignment import analyze
from audio_sync.chirp import generate_chirp
from audio_sync.config import AnalysisConfig, ChirpConfig, RenderConfig
from audio_sync.rendering import render_videos, validate_rendered_outputs
from audio_sync.reporting import save_alignment_overview
from audio_sync.timecodes import validate_timecodes_tar, write_timecodes_tar
from audio_sync.validation import validate_outputs

pytestmark = pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="FFmpeg is required for media integration tests.",
)


def _make_video(
    path: Path,
    peak_times: list[float],
    chirp_config: ChirpConfig,
    *,
    fps: int = 10,
) -> None:
    duration = 3.2
    samples = int(duration * chirp_config.sample_rate)
    generator = np.random.default_rng(9)
    audio = generator.normal(0.0, 0.002, samples).astype(np.float64)
    chirp = generate_chirp(chirp_config)
    for peak_time in peak_times:
        start = int(round(peak_time * chirp_config.sample_rate))
        audio[start : start + chirp.size] += chirp * 0.8
    wav_path = path.with_suffix(".wav")
    wavfile.write(wav_path, chirp_config.sample_rate, audio.astype(np.float64))
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c=0x345678:s=160x96:r={fps}:d={duration}",
        "-i",
        str(wav_path),
        "-shortest",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        str(path),
    ]
    subprocess.run(command, check=True)


def test_end_to_end_analysis_render_and_tar(tmp_path):
    inputs = tmp_path / "inputs"
    output = tmp_path / "output"
    inputs.mkdir()
    chirp_config = ChirpConfig(
        duration=0.08,
        sample_rate=16_000,
        start_frequency=900,
        end_frequency=3500,
        threshold=0.45,
        minimum_peak_distance=0.4,
    )
    _make_video(inputs / "reference.mp4", [0.5, 1.35, 2.45], chirp_config)
    _make_video(inputs / "target.mp4", [0.3, 1.15, 2.25], chirp_config, fps=12)

    bundle = analyze(
        inputs,
        output,
        AnalysisConfig(
            chirp=chirp_config,
            reference_video="reference.mp4",
            workers=2,
            match_window=0.04,
            ransac_threshold=0.01,
        ),
        output_fps=10.0,
    )
    target = next(video for video in bundle.videos if Path(video.media.path).name == "target.mp4")
    assert target.mapping.drift_scale == pytest.approx(1.0, abs=1e-4)
    assert target.mapping.offset_seconds == pytest.approx(0.2, abs=2e-3)
    bundle = analyze(
        inputs,
        output,
        AnalysisConfig(
            chirp=chirp_config,
            reference_video="reference.mp4",
            workers=2,
            match_window=0.04,
            ransac_threshold=0.01,
        ),
        output_fps=10.0,
    )
    assert bundle.parameters["cache"]["alignment_hit"] is True
    full_common_start = bundle.common_start
    full_frame_count = bundle.frame_count
    report = save_alignment_overview(bundle, output / "reports" / "alignment_overview.png")
    assert report.is_file() and report.stat().st_size > 0

    render_config = RenderConfig(
        output_fps=10.0,
        preset="ultrafast",
        crf=28,
        keep_audio=True,
        start_frame=5,
        end_frame=15,
    )
    rendered = render_videos(
        bundle,
        output / "synchronized_videos",
        render_config,
    )
    assert bundle.frame_count == 10
    assert bundle.common_start == pytest.approx(full_common_start + 0.5)
    assert bundle.frame_selection["start_frame"] == 5
    assert bundle.frame_selection["end_frame"] == 15
    assert bundle.frame_selection["full_frame_count"] == full_frame_count
    bundle.save(output / "alignment_results.json")
    validate_rendered_outputs(bundle, rendered)
    modification_times = [path.stat().st_mtime_ns for path in rendered]
    reused = render_videos(
        bundle,
        output / "synchronized_videos",
        render_config,
    )
    assert [path.stat().st_mtime_ns for path in reused] == modification_times

    tar_path = write_timecodes_tar(bundle, output / "timecode.tar", chunk_size=7)
    validate_timecodes_tar(tar_path, bundle)
    with tarfile.open(tar_path) as archive:
        names = archive.getnames()
        first_timecode = json.load(archive.extractfile(names[0]))
    selected_target = next(video for video in bundle.videos if Path(video.media.path).name == "target.mp4")
    expected_target_frame = selected_target.mapping.source_frame(
        full_common_start + 5 / bundle.output_fps,
        selected_target.media.fps,
    )
    expected_target_frame -= np.floor(expected_target_frame)
    assert names[0] == "frame000000/timecode.json"
    assert names[-1] == "frame000009/timecode.json"
    assert first_timecode["target.jpg"] == pytest.approx(expected_target_frame)
    summary = validate_outputs(
        output / "alignment_results.json",
        videos=True,
        timecodes_path=tar_path,
    )
    assert summary.videos_validated == 2
    assert summary.timecodes_validated is True
    assert summary.frame_count == 10
    assert len(rendered) == 2
    assert tar_path.is_file()
