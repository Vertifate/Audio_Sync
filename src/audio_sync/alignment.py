from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .cache import StageCache
from .chirp import ChirpDetector, DetectionResult
from .config import AnalysisConfig
from .media import (
    discover_videos,
    extract_audio_file,
    output_identities,
    probe_many,
    temporary_audio_path,
)
from .models import (
    AlignmentBundle,
    DetectionPeak,
    FitQuality,
    MediaInfo,
    TimeMapping,
    VideoAlignment,
)


class AlignmentError(RuntimeError):
    pass


@dataclass(frozen=True)
class PeakMatch:
    source_times: np.ndarray
    reference_times: np.ndarray


@dataclass(frozen=True)
class RobustFit:
    mapping: TimeMapping
    inlier_indices: list[int]
    outlier_indices: list[int]
    residuals: np.ndarray


def _chirp_cache_identity(config: AnalysisConfig) -> dict:
    value = config.chirp.to_dict()
    if config.chirp.reference_audio:
        path = Path(config.chirp.reference_audio).expanduser().resolve()
        stat = path.stat()
        value["reference_audio_identity"] = {
            "path": str(path),
            "size": stat.st_size,
            "modified_ns": stat.st_mtime_ns,
        }
    return value


def _greedy_match(
    reference: np.ndarray,
    source: np.ndarray,
    scale: float,
    offset: float,
    window: float,
) -> PeakMatch:
    transformed = source * np.float64(scale) + np.float64(offset)
    source_matches: list[float] = []
    reference_matches: list[float] = []
    reference_used = np.zeros(reference.size, dtype=bool)
    for source_index, predicted in enumerate(transformed):
        position = int(np.searchsorted(reference, predicted))
        candidates = []
        if position < reference.size:
            candidates.append(position)
        if position > 0:
            candidates.append(position - 1)
        unused = [
            index
            for index in candidates
            if not reference_used[index] and abs(float(reference[index] - predicted)) <= window
        ]
        if not unused:
            continue
        best = min(unused, key=lambda index: abs(float(reference[index] - predicted)))
        reference_used[best] = True
        source_matches.append(float(source[source_index]))
        reference_matches.append(float(reference[best]))
    if not source_matches:
        return PeakMatch(np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64))
    order = np.argsort(np.asarray(reference_matches, dtype=np.float64))
    return PeakMatch(
        np.asarray(source_matches, dtype=np.float64)[order],
        np.asarray(reference_matches, dtype=np.float64)[order],
    )


def _candidate_scales(reference: np.ndarray, source: np.ndarray) -> list[float]:
    reference_gaps = []
    source_gaps = []
    for lag in range(1, min(4, reference.size)):
        reference_gaps.extend((reference[lag:] - reference[:-lag]).tolist())
    for lag in range(1, min(4, source.size)):
        source_gaps.extend((source[lag:] - source[:-lag]).tolist())
    counts: dict[float, int] = {}
    for reference_gap in reference_gaps:
        if reference_gap <= 0:
            continue
        for source_gap in source_gaps:
            if source_gap <= 0:
                continue
            ratio = float(np.float64(reference_gap) / np.float64(source_gap))
            if 0.95 <= ratio <= 1.05:
                rounded = round(ratio, 7)
                counts[rounded] = counts.get(rounded, 0) + 1
    by_support = sorted(counts, key=lambda value: (-counts[value], abs(value - 1.0)))[:24]
    by_proximity = sorted(counts, key=lambda value: abs(value - 1.0))[:8]
    return list(dict.fromkeys([1.0, *by_support, *by_proximity]))


def _candidate_offsets(
    reference: np.ndarray,
    source: np.ndarray,
    scale: float,
    window: float,
) -> np.ndarray:
    offsets = (reference[:, None] - source[None, :] * np.float64(scale)).ravel()
    if offsets.size <= 256:
        return np.unique(np.round(offsets, decimals=9))
    bin_width = max(window / 2.0, 1e-6)
    bins = np.rint(offsets / np.float64(bin_width)).astype(np.int64)
    unique_bins, counts = np.unique(bins, return_counts=True)
    order = np.argsort(counts)[::-1][:24]
    candidates = []
    for bin_value in unique_bins[order]:
        values = offsets[bins == bin_value]
        candidates.append(float(np.median(values)))
    return np.asarray(candidates, dtype=np.float64)


def match_peak_sequences(
    reference_times: Iterable[float],
    source_times: Iterable[float],
    *,
    window: float,
) -> PeakMatch:
    """
    Match peak sequences without assuming similar recording start times.

    Candidate offsets come from every cross-sequence peak pair. Candidate clock
    scales also use short interval signatures, making the matching tolerant of
    missed and spurious detections.
    """
    reference = np.sort(np.asarray(list(reference_times), dtype=np.float64))
    source = np.sort(np.asarray(list(source_times), dtype=np.float64))
    if reference.size == 0 or source.size == 0:
        return PeakMatch(np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64))
    if reference.size == 1 or source.size == 1:
        return PeakMatch(
            np.asarray([source[0]], dtype=np.float64),
            np.asarray([reference[0]], dtype=np.float64),
        )

    best: PeakMatch | None = None
    best_score: tuple[int, float, float, float] | None = None
    for scale in _candidate_scales(reference, source):
        offsets = _candidate_offsets(reference, source, scale, window)
        for offset in offsets:
            match = _greedy_match(reference, source, scale, float(offset), window)
            count = int(match.source_times.size)
            if count == 0:
                continue
            predicted = match.source_times * np.float64(scale) + np.float64(offset)
            residual = match.reference_times - predicted
            rms = float(np.sqrt(np.mean(np.square(residual), dtype=np.float64)))
            span = float(match.reference_times[-1] - match.reference_times[0]) if count > 1 else 0.0
            # Prefer more evidence, longer coverage, lower residual, and plausible drift.
            score = (count, span, -rms, -abs(scale - 1.0))
            if best_score is None or score > best_score:
                best = match
                best_score = score
    assert best is not None
    return best


def robust_linear_fit(
    source_times: Iterable[float],
    reference_times: Iterable[float],
    *,
    residual_threshold: float,
) -> RobustFit:
    source = np.asarray(list(source_times), dtype=np.float64)
    reference = np.asarray(list(reference_times), dtype=np.float64)
    if source.shape != reference.shape or source.ndim != 1 or source.size == 0:
        raise AlignmentError("At least one paired synchronization point is required.")
    if source.size == 1:
        mapping = TimeMapping(1.0, float(reference[0] - source[0]))
        return RobustFit(mapping, [0], [], np.zeros(1, dtype=np.float64))

    hypotheses: list[tuple[int, int]] = []
    if source.size <= 64:
        hypotheses = [
            (left, right)
            for left in range(source.size)
            for right in range(left + 1, source.size)
            if source[right] != source[left]
        ]
    else:
        generator = np.random.default_rng(0)
        pairs = generator.integers(0, source.size, size=(2048, 2))
        hypotheses = [
            (int(left), int(right))
            for left, right in pairs
            if left != right and source[left] != source[right]
        ]
    best_mask: np.ndarray | None = None
    best_score: tuple[int, float, float] | None = None
    for left, right in hypotheses:
        scale = float((reference[right] - reference[left]) / (source[right] - source[left]))
        if not (0.95 <= scale <= 1.05):
            continue
        offset = float(reference[left] - source[left] * np.float64(scale))
        residuals = np.abs(reference - (source * np.float64(scale) + np.float64(offset)))
        mask = residuals <= residual_threshold
        count = int(np.count_nonzero(mask))
        if count < 2:
            continue
        rms = float(np.sqrt(np.mean(np.square(residuals[mask]), dtype=np.float64)))
        coverage = float(np.ptp(reference[mask])) if count > 1 else 0.0
        score = (count, coverage, -rms)
        if best_score is None or score > best_score:
            best_mask = mask
            best_score = score

    if best_mask is None:
        best_mask = np.ones(source.size, dtype=bool)
    design = np.column_stack((source[best_mask], np.ones(np.count_nonzero(best_mask), dtype=np.float64)))
    coefficients, *_ = np.linalg.lstsq(design, reference[best_mask], rcond=None)
    scale, offset = (float(coefficients[0]), float(coefficients[1]))
    if not (0.95 <= scale <= 1.05):
        raise AlignmentError(
            f"Estimated drift scale {scale:.9f} is outside the supported range [0.95, 1.05]."
        )
    residuals = reference - (source * np.float64(scale) + np.float64(offset))
    final_mask = np.abs(residuals) <= residual_threshold
    if np.count_nonzero(final_mask) >= 2 and not np.array_equal(final_mask, best_mask):
        design = np.column_stack(
            (source[final_mask], np.ones(np.count_nonzero(final_mask), dtype=np.float64))
        )
        coefficients, *_ = np.linalg.lstsq(design, reference[final_mask], rcond=None)
        scale, offset = float(coefficients[0]), float(coefficients[1])
        residuals = reference - (source * np.float64(scale) + np.float64(offset))
    inliers = np.flatnonzero(final_mask).astype(int).tolist()
    if len(inliers) < 2:
        # Two points are the minimum for drift; preserve all exact input pairs.
        inliers = list(range(source.size))
        final_mask = np.ones(source.size, dtype=bool)
    outliers = np.flatnonzero(~final_mask).astype(int).tolist()
    return RobustFit(TimeMapping(scale, offset), inliers, outliers, residuals)


def calculate_common_interval(videos: Iterable[VideoAlignment]) -> tuple[float, float]:
    windows = []
    for video in videos:
        start = video.mapping.offset_seconds
        end = start + video.media.duration * video.mapping.drift_scale
        windows.append((float(start), float(end)))
    if not windows:
        raise AlignmentError("No aligned videos are available.")
    common_start = max(start for start, _ in windows)
    common_end = min(end for _, end in windows)
    if common_end <= common_start:
        raise AlignmentError(
            f"No common valid interval exists (start={common_start:.9f}, end={common_end:.9f})."
        )
    return float(common_start), float(common_end)


def _quality(fit: RobustFit, match: PeakMatch) -> FitQuality:
    inlier_residuals = fit.residuals[np.asarray(fit.inlier_indices, dtype=int)]
    rms = (
        float(np.sqrt(np.mean(np.square(inlier_residuals), dtype=np.float64)))
        if inlier_residuals.size
        else 0.0
    )
    maximum = float(np.max(np.abs(inlier_residuals))) if inlier_residuals.size else 0.0
    coverage = (
        float(np.ptp(match.reference_times[np.asarray(fit.inlier_indices, dtype=int)]))
        if len(fit.inlier_indices) > 1
        else 0.0
    )
    if len(fit.inlier_indices) == 1:
        confidence = "low"
    elif len(fit.inlier_indices) == 2 or coverage < 5.0:
        confidence = "medium"
    else:
        confidence = "high"
    return FitQuality(
        confidence=confidence,
        matched_count=int(match.source_times.size),
        inlier_count=len(fit.inlier_indices),
        outlier_count=len(fit.outlier_indices),
        rms_error_seconds=rms,
        max_error_seconds=maximum,
        coverage_seconds=coverage,
    )


def _select_reference(
    media: list[MediaInfo],
    detections: dict[str, DetectionResult],
    requested: str | None,
    *,
    match_window: float,
    residual_threshold: float,
) -> tuple[MediaInfo, dict]:
    if requested:
        requested_path = Path(requested).expanduser()
        matches = [
            item
            for item in media
            if Path(item.path).resolve() == requested_path.resolve() or Path(item.path).name == requested
        ]
        if len(matches) != 1:
            raise AlignmentError(
                "Reference video must identify exactly one discovered input; "
                f"got {len(matches)} matches for {requested!r}."
            )
        selected = matches[0]
        return selected, {"mode": "explicit", "reason": "selected by --reference-video"}

    preliminary = []
    for item in media:
        peaks = detections[item.path].peaks
        span = peaks[-1].time_seconds - peaks[0].time_seconds if len(peaks) > 1 else 0.0
        mean_strength = (
            float(np.mean([peak.correlation for peak in peaks], dtype=np.float64)) if peaks else 0.0
        )
        coverage_ratio = span / item.duration if item.duration else 0.0
        preliminary_score = len(peaks) * 10.0 + coverage_ratio * 5.0 + mean_strength
        preliminary.append(
            (
                preliminary_score,
                len(peaks),
                coverage_ratio,
                mean_strength,
                item,
            )
        )
    preliminary.sort(key=lambda row: (-row[0], Path(row[4].path).name.casefold()))
    shortlist_limit = len(preliminary) if len(preliminary) <= 12 else 8
    shortlist = preliminary[:shortlist_limit]

    scores = []
    for _, peak_count, coverage_ratio, mean_strength, item in shortlist:
        peaks = detections[item.path].peaks
        pair_inliers: list[int] = []
        pair_rms: list[float] = []
        for other in media:
            if other.path == item.path:
                continue
            other_peaks = detections[other.path].peaks
            try:
                match = match_peak_sequences(
                    (peak.time_seconds for peak in peaks),
                    (peak.time_seconds for peak in other_peaks),
                    window=match_window,
                )
                fit = robust_linear_fit(
                    match.source_times,
                    match.reference_times,
                    residual_threshold=residual_threshold,
                )
            except AlignmentError:
                continue
            pair_inliers.append(len(fit.inlier_indices))
            residuals = fit.residuals[np.asarray(fit.inlier_indices, dtype=int)]
            pair_rms.append(
                float(np.sqrt(np.mean(np.square(residuals), dtype=np.float64))) if residuals.size else 0.0
            )
        connected = len(pair_inliers)
        minimum_inliers = min(pair_inliers, default=0)
        total_inliers = sum(pair_inliers)
        mean_rms = float(np.mean(pair_rms, dtype=np.float64)) if pair_rms else math.inf
        score = (
            connected * 1000.0
            + minimum_inliers * 100.0
            + total_inliers * 10.0
            + coverage_ratio * 5.0
            + mean_strength
            - (mean_rms if math.isfinite(mean_rms) else 100.0)
        )
        scores.append(
            (
                score,
                connected,
                minimum_inliers,
                total_inliers,
                coverage_ratio,
                mean_strength,
                mean_rms,
                peak_count,
                item,
            )
        )
    scores.sort(key=lambda row: (-row[0], Path(row[8].path).name.casefold()))
    selected_row = scores[0]
    selected = selected_row[8]
    return selected, {
        "mode": "automatic",
        "score": float(selected_row[0]),
        "reason": (
            "highest weighted score from pairwise fit connectivity, minimum/total inliers, "
            "timeline coverage, correlation, and residual error"
        ),
        "components": {
            "connected_videos": selected_row[1],
            "minimum_pair_inliers": selected_row[2],
            "total_pair_inliers": selected_row[3],
            "coverage_ratio": float(selected_row[4]),
            "mean_correlation": float(selected_row[5]),
            "mean_pair_rms_seconds": (float(selected_row[6]) if math.isfinite(selected_row[6]) else None),
            "peak_count": selected_row[7],
            "shortlist_size": shortlist_limit,
            "input_video_count": len(media),
        },
        "candidates": [
            {
                "file": row[8].path,
                "score": float(row[0]),
                "connected_videos": row[1],
                "minimum_pair_inliers": row[2],
                "total_pair_inliers": row[3],
                "peak_count": row[7],
            }
            for row in scores
        ],
    }


def _detect_one(
    media: MediaInfo,
    detector: ChirpDetector,
    config: AnalysisConfig,
    cache: StageCache,
) -> DetectionResult:
    key = cache.key(
        "detections",
        media.identity,
        {
            "chirp": _chirp_cache_identity(config),
            "chunk_seconds": 300.0,
            "audio_to_video_timeline_offset": media.audio_start_time - media.start_time,
            "detector_schema": 3,
        },
    )
    if not config.force:
        cached = cache.load_json("detections", key)
        if cached is not None:
            return DetectionResult.from_dict(cached)
    audio_key = cache.key(
        "audio",
        media.identity,
        {"sample_rate": config.chirp.sample_rate, "channels": 1, "format": "f64le"},
    )
    audio_path = cache.binary_path("audio", audio_key, ".f64") or temporary_audio_path()
    remove_after = not cache.enabled
    try:
        extract_audio_file(
            media,
            config.chirp.sample_rate,
            audio_path,
            force=config.force,
        )
        audio = np.memmap(audio_path, dtype="<f8", mode="r")
        result = detector.detect(audio)
        del audio
        timeline_offset = media.audio_start_time - media.start_time
        if timeline_offset:
            result = DetectionResult(
                peaks=[
                    DetectionPeak(
                        time_seconds=peak.time_seconds + timeline_offset,
                        correlation=peak.correlation,
                        prominence=peak.prominence,
                    )
                    for peak in result.peaks
                ],
                sample_rate=result.sample_rate,
                audio_duration=result.audio_duration,
                maximum_correlation=result.maximum_correlation,
            )
    finally:
        if remove_after:
            audio_path.unlink(missing_ok=True)
    cache.save_json("detections", key, result.to_dict())
    return result


def analyze(
    input_dir: str | Path,
    output_dir: str | Path,
    config: AnalysisConfig,
    *,
    output_fps: float | None = None,
    progress: Callable[[str, int, int], None] | None = None,
) -> AlignmentBundle:
    config.validate()
    started = time.monotonic()
    output_root = Path(output_dir).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    cache = StageCache(config.cache_dir or output_root / ".cache")
    paths = discover_videos(input_dir, recursive=config.recursive)
    input_root = Path(input_dir).expanduser().resolve()
    if input_root in output_root.parents:
        paths = [path for path in paths if output_root not in path.parents]
    if len(paths) < 2:
        raise AlignmentError("At least two input videos must remain after excluding the output directory.")
    media = probe_many(paths, cache=cache, force=config.force, workers=config.workers)
    if progress is not None:
        progress("metadata", len(media), len(media))
    alignment_key = cache.key(
        "alignment",
        [item.identity for item in media],
        {
            "schema": 5,
            "chirp": _chirp_cache_identity(config),
            "match_window": config.match_window,
            "ransac_threshold": config.ransac_threshold,
            "reference_video": config.reference_video,
            "output_fps": output_fps,
        },
    )
    if not config.force:
        cached_alignment = cache.load_json("alignment", alignment_key)
        if cached_alignment is not None:
            bundle = AlignmentBundle.from_dict(cached_alignment)
            bundle.parameters["cache"] = {"alignment_hit": True}
            bundle.save(output_root / "alignment_results.json")
            if progress is not None:
                progress("alignment-cache", 1, 1)
            return bundle
    detector = ChirpDetector(config.chirp)
    detections: dict[str, DetectionResult] = {}
    with ThreadPoolExecutor(max_workers=config.workers) as pool:
        futures = {pool.submit(_detect_one, item, detector, config, cache): item for item in media}
        for completed_count, future in enumerate(as_completed(futures), start=1):
            item = futures[future]
            detections[item.path] = future.result()
            if progress is not None:
                progress("detections", completed_count, len(media))
    missing = [item.path for item in media if not detections[item.path].peaks]
    if missing:
        formatted = "\n".join(f"  - {path}" for path in missing)
        raise AlignmentError(f"No valid Chirp synchronization point was detected in:\n{formatted}")

    reference, selection = _select_reference(
        media,
        detections,
        config.reference_video,
        match_window=config.match_window,
        residual_threshold=config.ransac_threshold,
    )
    reference_peaks = detections[reference.path].peaks
    names = output_identities(media)
    ordered_media = [reference, *(item for item in media if item.path != reference.path)]
    alignments: list[VideoAlignment] = []

    for item in ordered_media:
        peaks = detections[item.path].peaks
        output_name, timecode_key = names[item.path]
        if item.path == reference.path:
            peak_times = [float(peak.time_seconds) for peak in peaks]
            zero_residuals = np.zeros(len(peak_times), dtype=np.float64)
            fit = RobustFit(
                TimeMapping(),
                list(range(len(peak_times))),
                [],
                zero_residuals,
            )
            match = PeakMatch(
                np.asarray(peak_times, dtype=np.float64),
                np.asarray(peak_times, dtype=np.float64),
            )
        else:
            match = match_peak_sequences(
                (peak.time_seconds for peak in reference_peaks),
                (peak.time_seconds for peak in peaks),
                window=config.match_window,
            )
            if match.source_times.size == 0:
                raise AlignmentError(f"Could not match any Chirp peaks for {item.path}.")
            fit = robust_linear_fit(
                match.source_times,
                match.reference_times,
                residual_threshold=config.ransac_threshold,
            )
            if match.source_times.size >= 2:
                refined = _greedy_match(
                    np.asarray([peak.time_seconds for peak in reference_peaks], dtype=np.float64),
                    np.asarray([peak.time_seconds for peak in peaks], dtype=np.float64),
                    fit.mapping.drift_scale,
                    fit.mapping.offset_seconds,
                    config.match_window,
                )
                if refined.source_times.size >= match.source_times.size:
                    match = refined
                    fit = robust_linear_fit(
                        match.source_times,
                        match.reference_times,
                        residual_threshold=config.ransac_threshold,
                    )
        alignments.append(
            VideoAlignment(
                media=item,
                output_name=output_name,
                timecode_key=timecode_key,
                mapping=fit.mapping,
                detected_peaks=list(peaks),
                matched_source_times=match.source_times.astype(np.float64).tolist(),
                matched_reference_times=match.reference_times.astype(np.float64).tolist(),
                inlier_indices=fit.inlier_indices,
                outlier_indices=fit.outlier_indices,
                quality=_quality(fit, match),
            )
        )
        if progress is not None:
            progress("alignment", len(alignments), len(ordered_media))

    common_start, common_end = calculate_common_interval(alignments)
    chosen_fps = float(output_fps if output_fps is not None else reference.fps)
    if not math.isfinite(chosen_fps) or chosen_fps <= 0:
        raise AlignmentError("Output FPS must be a positive finite number.")
    frame_count = int(math.floor((common_end - common_start) * chosen_fps + 1e-9))
    if frame_count <= 0:
        raise AlignmentError("The common interval is shorter than one output frame.")
    bundle = AlignmentBundle(
        generated_at=datetime.now(timezone.utc).isoformat(),
        input_dir=str(Path(input_dir).expanduser().resolve()),
        reference_video=reference.path,
        reference_selection=selection,
        chirp=config.chirp.to_dict(),
        parameters={
            "match_window": float(config.match_window),
            "ransac_threshold": float(config.ransac_threshold),
            "recursive": config.recursive,
            "workers": config.workers,
            "analysis_elapsed_seconds": float(time.monotonic() - started),
            "cache": {"alignment_hit": False},
        },
        videos=alignments,
        common_start=common_start,
        common_end=common_end,
        output_fps=chosen_fps,
        frame_count=frame_count,
    )
    cache.save_json("alignment", alignment_key, bundle.to_dict())
    bundle.save(output_root / "alignment_results.json")
    return bundle
