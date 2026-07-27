from __future__ import annotations

from pathlib import Path

import numpy as np

from .models import AlignmentBundle


def save_alignment_overview(bundle: AlignmentBundle, output_path: str | Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = max(len(bundle.videos), 1)
    figure, axes = plt.subplots(rows, 2, figsize=(13, max(3.4 * rows, 4.0)), squeeze=False)
    reference_name = Path(bundle.reference_video).name
    for row, video in enumerate(bundle.videos):
        axis_match, axis_residual = axes[row]
        source = np.asarray(video.matched_source_times, dtype=np.float64)
        reference = np.asarray(video.matched_reference_times, dtype=np.float64)
        inlier = np.zeros(source.size, dtype=bool)
        inlier[np.asarray(video.inlier_indices, dtype=int)] = True
        outlier = ~inlier

        if source.size:
            axis_match.scatter(source[inlier], reference[inlier], color="#176b87", label="inlier")
            if np.any(outlier):
                axis_match.scatter(
                    source[outlier],
                    reference[outlier],
                    marker="x",
                    color="#c33c54",
                    label="outlier",
                )
            line_x = np.asarray([source.min(), source.max()], dtype=np.float64)
            line_y = np.asarray(video.mapping.to_reference(line_x), dtype=np.float64)
            axis_match.plot(line_x, line_y, color="#243b53", linewidth=1.4, label="fit")
            residuals = reference - np.asarray(video.mapping.to_reference(source), dtype=np.float64)
            axis_residual.axhline(0.0, color="#66788a", linewidth=1.0)
            axis_residual.scatter(reference[inlier], residuals[inlier] * 1000.0, color="#176b87")
            if np.any(outlier):
                axis_residual.scatter(
                    reference[outlier],
                    residuals[outlier] * 1000.0,
                    marker="x",
                    color="#c33c54",
                )
        name = Path(video.media.path).name
        axis_match.set_title(f"{name} → {reference_name}")
        axis_match.set_xlabel("source time (s)")
        axis_match.set_ylabel("reference time (s)")
        axis_match.grid(alpha=0.25)
        if source.size:
            axis_match.legend(loc="best")
        axis_residual.set_title(
            f"residuals · scale={video.mapping.drift_scale:.9g} · offset={video.mapping.offset_seconds:.6g}s"
        )
        axis_residual.set_xlabel("reference time (s)")
        axis_residual.set_ylabel("residual (ms)")
        axis_residual.grid(alpha=0.25)

    figure.suptitle(
        f"Audio Sync alignment · common interval [{bundle.common_start:.6g}, {bundle.common_end:.6g}) s",
        fontsize=14,
    )
    figure.tight_layout()
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.stem}.tmp{target.suffix}")
    figure.savefig(temporary, dpi=160)
    plt.close(figure)
    temporary.replace(target)
    return target
