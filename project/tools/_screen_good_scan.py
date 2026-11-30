"""Find a generation-3 tumor scan whose blind DAS region lies near the label."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parent.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from data_loader.bmid_loader import (  # noqa: E402
    _load_fd_cube,
    bmid_frequencies_hz,
    list_bmid_scans,
)
from reconstruction.das import das_from_frequency  # noqa: E402
from reconstruction.reconstruction_manager import (  # noqa: E402
    ReconstructionConfig,
    antenna_positions_from_config,
    apply_clutter_removal,
)
from roi.roi_detector import detect_rois, roi_centroid_meters  # noqa: E402

FD = PROJECT.parent / "umbmid" / "simple-clean" / "matlab-data3" / "fd_data_gen_three_s21.mat"


def main() -> None:
    scans = list_bmid_scans(str(FD))
    _name, cube = _load_fd_cube(str(FD))
    freqs = bmid_frequencies_hz()
    config = ReconstructionConfig(
        x_span=(-0.06, 0.06),
        y_span=(-0.06, 0.06),
        n_x=64,
        n_y=64,
        antenna_radius=0.18,
        wave_speed=2.1e8,
        clutter_removal="rotational_mean",
    )
    positions = antenna_positions_from_config(cube.shape[2], config)
    grid_x = np.linspace(config.x_span[0], config.x_span[1], config.n_x)
    grid_y = np.linspace(config.y_span[0], config.y_span[1], config.n_y)
    rows = []
    for info in scans:
        if not info.has_tumor or info.tum_x_cm is None or info.tum_y_cm is None:
            continue
        data = apply_clutter_removal(np.asarray(cube[info.index], dtype=complex), "rotational_mean")
        image = das_from_frequency(
            data,
            freqs,
            positions,
            grid_x,
            grid_y,
            wave_speed=config.wave_speed,
        )
        rois = detect_rois(
            image,
            prefer_off_center=False,
            tight_peak=False,
            x_span=config.x_span,
            y_span=config.y_span,
            prior_weight=0.0,
            max_rois=4,
            min_score_ratio=0.28,
        )
        if not rois:
            continue
        centroid = roi_centroid_meters(rois[0], image.shape, config.x_span, config.y_span)
        dist = float(
            np.hypot(centroid[0] - info.tum_x_cm / 100.0, centroid[1] - info.tum_y_cm / 100.0) * 100.0
        )
        rows.append(
            (
                dist,
                info.index,
                info.phant_id,
                info.tum_diam_cm,
                info.tum_x_cm,
                info.tum_y_cm,
                centroid[0] * 100.0,
                centroid[1] * 100.0,
            )
        )
    rows.sort()
    print(f"tumor scans {len(rows)}")
    for row in rows[:12]:
        dist, index, phant, diam, tx, ty, cx, cy = row
        print(
            f"idx {index:3d} {phant:8} diam {diam:4.1f} label ({tx:5.2f},{ty:5.2f}) "
            f"region ({cx:5.2f},{cy:5.2f}) err {dist:4.2f} cm"
        )


if __name__ == "__main__":
    main()
