"""Write slide-sized tumour-detection figures.

The bar chart is the official fair-test score. The picture is one gen3
phantom: a tumour scan and a healthy scan, reconstructed the same way the
localiser does (empty chamber removed, rotational mean removed, coherent DAS,
1-4 GHz). The box is the blind image rule. The green cross is the label and
is not an input to that rule.

Usage:
    python tools/export_detection_slides.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from scipy.ndimage import gaussian_filter

PROJECT = Path(__file__).resolve().parent.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from classification.features import calibrate_empty  # noqa: E402
from classification.predict import LOW_BAND_HZ, recon_config  # noqa: E402
from data_loader.bmid_loader import _load_fd_cube, bmid_frequencies_hz  # noqa: E402
from reconstruction.bmid_geometry import remove_rotational_mean  # noqa: E402
from reconstruction.das import das_coherent_from_frequency  # noqa: E402
from reconstruction.reconstruction_manager import _build_grid, antenna_positions_from_config  # noqa: E402
from roi.roi_detector import classify_tumor_candidate, detect_rois  # noqa: E402
from tools.build_classification_features import GENERATIONS, scan_records  # noqa: E402

OUT = PROJECT / "results" / "slides"
SUMMARY = PROJECT / "results" / "classification" / "final_summary.json"
NAVY = "#1b365d"


def _pick_pair(records: list[dict]) -> tuple[dict, dict]:
    grouped: dict[str, list[dict]] = {}
    for record in records:
        if record["group"] in ("tumor", "healthy_fib"):
            grouped.setdefault(record["phant_id"], []).append(record)
    for phant_id in sorted(grouped):
        rows = grouped[phant_id]
        tumours = [
            row for row in rows
            if row["group"] == "tumor"
            and row["tum_x_cm"] == row["tum_x_cm"]
            and 1.5 <= float(row["tum_diam_cm"]) <= 3.0
        ]
        healthy = [row for row in rows if row["group"] == "healthy_fib"]
        if tumours and healthy:
            return tumours[0], healthy[0]
    raise RuntimeError("no gen3 phantom with both a 1.5-3 cm tumour and a healthy scan")


def _image(raw: np.ndarray, reference: np.ndarray, generation: str, radius_cm: float) -> np.ndarray:
    freqs = bmid_frequencies_hz()
    cal = remove_rotational_mean(calibrate_empty(raw, reference))
    low = (freqs >= LOW_BAND_HZ[0]) & (freqs <= LOW_BAND_HZ[1])
    config = recon_config(generation, radius_cm)
    positions = antenna_positions_from_config(raw.shape[1], config)
    grid_x, grid_y = _build_grid(config.x_span, config.y_span, n_x=config.n_x, n_y=config.n_y)
    return das_coherent_from_frequency(
        cal[low], freqs[low], positions, grid_x, grid_y, wave_speed=config.wave_speed
    )


def _draw(ax, image: np.ndarray, title: str, tumor_xy_cm: tuple[float, float] | None) -> str:
    rois = detect_rois(image, x_span=(-0.06, 0.06), y_span=(-0.06, 0.06), max_rois=1, min_score_ratio=0.28)
    roi = rois[0]
    call = classify_tumor_candidate(image, roi)
    extent = [-6, 6, -6, 6]
    vmin, vmax = np.percentile(image, [5, 99])
    ax.imshow(image, cmap="inferno", origin="lower", extent=extent, vmin=vmin, vmax=vmax, interpolation="bicubic")
    x_axis = np.linspace(-6, 6, image.shape[1])
    y_axis = np.linspace(-6, 6, image.shape[0])
    x0, y0, x1, y1 = roi.bounding_box
    ax.add_patch(Rectangle(
        (x_axis[max(0, x0)], y_axis[max(0, y0)]),
        x_axis[min(image.shape[1] - 1, x1 - 1)] - x_axis[max(0, x0)],
        y_axis[min(image.shape[0] - 1, y1 - 1)] - y_axis[max(0, y0)],
        linewidth=2.0, edgecolor="cyan", facecolor="none",
    ))
    smooth = gaussian_filter(image, 1.0)
    iy, ix = np.unravel_index(int(np.argmax(smooth)), smooth.shape)
    ax.plot(x_axis[ix], y_axis[iy], marker="o", color="white", markersize=9, markeredgecolor="black", markeredgewidth=1.2)
    if tumor_xy_cm is not None:
        ax.plot(tumor_xy_cm[0], tumor_xy_cm[1], marker="x", color="#7CFF6B", markersize=12, markeredgewidth=2.4)
    word = "YES" if call.is_tumor_candidate else "NO"
    ax.set_title(f"{title}\nImage rule: {word}  (confidence {call.confidence:.2f})", color=NAVY, fontsize=13, pad=8)
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("y (cm)")
    return word


def scores_figure(summary: dict) -> None:
    det = summary["main"]["detection"]["nested"]["auc"]["mean"]
    follow = summary["twin_baseline"]["detection"]["nested"]["auc"]["mean"]
    rule = summary["main"]["detection"]["rule_based"]["auc"]
    labels = ["Image rule\n(no training)", "First scan\n(trained forest)", "Follow-up\n(earlier healthy scan)"]
    values = [100 * rule, 100 * det, 100 * follow]
    colors = ["#8fa8c8", "#2e8b57", "#1f6f43"]
    fig, ax = plt.subplots(figsize=(13.3, 7.5))
    bars = ax.bar(labels, values, color=colors, width=0.62)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 1.5, f"{value:.0f}", ha="center", va="bottom", fontsize=18, color=NAVY)
    ax.axhline(50, color="#666666", linestyle="--", linewidth=1)
    ax.text(2.35, 52, "coin flip", color="#666666", fontsize=11)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Tumour-versus-healthy score  /  100", fontsize=13)
    ax.set_title("Tumour detection on UM-BMID phantoms\nResearch score. Not a clinical diagnosis.", color=NAVY, fontsize=18, pad=12)
    ax.tick_params(labelsize=13)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "01_detection_scores.png", dpi=160)
    plt.close(fig)


def example_figure(tumour: dict, healthy: dict, tumour_image: np.ndarray, healthy_image: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.3, 7.5))
    diam = float(tumour["tum_diam_cm"])
    _draw(
        axes[0],
        tumour_image,
        f"Gen3 tumour phantom {tumour['phant_id']}\nlabelled diameter {diam:g} cm",
        (float(tumour["tum_x_cm"]), float(tumour["tum_y_cm"])),
    )
    _draw(axes[1], healthy_image, f"Same phantom, healthy scan\n{healthy['phant_id']}", None)
    fig.suptitle(
        "Cyan box = image rule. White dot = image peak, the localiser. Green cross = labelled tumour, not used to draw the box.\n"
        "This rule says YES on the healthy scan too, which is why its fair-test score is 50. Not a clinical diagnosis.",
        color=NAVY, fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(OUT / "02_gen3_tumour_and_healthy.png", dpi=160)
    plt.close(fig)


def _pick_same_sitting(records: list[dict]) -> tuple[dict, dict]:
    """Tumour and healthy scan from the same phantom and the same sitting."""
    grouped: dict[tuple, list[dict]] = {}
    for record in records:
        if record["group"] in ("tumor", "healthy_fib"):
            grouped.setdefault((record["phant_id"], record["n_session"]), []).append(record)
    for _key, rows in sorted(grouped.items(), key=lambda item: str(item[0])):
        tumours = [
            row for row in rows
            if row["group"] == "tumor"
            and row["tum_x_cm"] == row["tum_x_cm"]
            and 1.5 <= float(row["tum_diam_cm"]) <= 3.0
        ]
        healthy = [row for row in rows if row["group"] == "healthy_fib"]
        if tumours and healthy:
            return tumours[0], healthy[0]
    raise RuntimeError("no gen3 sitting with both a 1.5-3 cm tumour and a healthy scan")


def _follow_image(
    tumour_raw: np.ndarray,
    tumour_empty: np.ndarray,
    healthy_raw: np.ndarray,
    healthy_empty: np.ndarray,
    generation: str,
    radius_cm: float,
) -> np.ndarray:
    """Tumour scan after its same-sitting healthy scan has been subtracted."""
    freqs = bmid_frequencies_hz()
    tumour_cal = calibrate_empty(tumour_raw, tumour_empty)
    healthy_cal = calibrate_empty(healthy_raw, healthy_empty)
    residual = remove_rotational_mean(tumour_cal - healthy_cal)
    low = (freqs >= LOW_BAND_HZ[0]) & (freqs <= LOW_BAND_HZ[1])
    config = recon_config(generation, radius_cm)
    positions = antenna_positions_from_config(tumour_raw.shape[1], config)
    grid_x, grid_y = _build_grid(config.x_span, config.y_span, n_x=config.n_x, n_y=config.n_y)
    return das_coherent_from_frequency(
        residual[low], freqs[low], positions, grid_x, grid_y, wave_speed=config.wave_speed
    )


def _gui_card(
    image: np.ndarray,
    score: int,
    headline: str,
    subtitle: str,
    lines: list[str],
    tumor_xy_cm: tuple[float, float],
    path: Path,
    banner: str,
) -> None:
    """One GUI-style result card. The big number is the fair-test score of that method."""
    fig = plt.figure(figsize=(13.3, 7.5), facecolor="white")
    header = fig.add_axes((0.035, 0.78, 0.93, 0.17))
    header.set_xlim(0, 1)
    header.set_ylim(0, 1)
    header.axis("off")
    header.add_patch(Rectangle((0, 0), 1, 1, color=banner, transform=header.transAxes))
    header.text(0.03, 0.66, headline, color="white", fontsize=20, fontweight="bold", va="center")
    header.text(0.03, 0.28, subtitle, color="#e6eef8", fontsize=12, va="center")
    header.text(0.97, 0.50, str(score), color="white", fontsize=46, fontweight="bold", ha="right", va="center")

    ax = fig.add_axes((0.06, 0.10, 0.52, 0.62))
    extent = [-6, 6, -6, 6]
    vmin, vmax = np.percentile(image, [5, 99])
    ax.imshow(image, cmap="inferno", origin="lower", extent=extent, vmin=vmin, vmax=vmax, interpolation="bicubic")
    x_axis = np.linspace(-6, 6, image.shape[1])
    y_axis = np.linspace(-6, 6, image.shape[0])
    smooth = gaussian_filter(image, 1.0)
    iy, ix = np.unravel_index(int(np.argmax(smooth)), smooth.shape)
    ax.plot(x_axis[ix], y_axis[iy], marker="o", color="white", markersize=10, markeredgecolor="black", markeredgewidth=1.2, label="Image peak")
    ax.plot(tumor_xy_cm[0], tumor_xy_cm[1], marker="x", color="#7CFF6B", markersize=12, markeredgewidth=2.4, label="Labelled tumour")
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("y (cm)")
    ax.legend(loc="upper right", fontsize=9, frameon=True)
    ax.set_title("Reconstruction, 1–4 GHz", color=NAVY, fontsize=12)

    note = fig.add_axes((0.62, 0.10, 0.34, 0.62))
    note.set_xlim(0, 1)
    note.set_ylim(0, 1)
    note.axis("off")
    note.text(0.0, 0.98, "\n\n".join(lines), color=NAVY, fontsize=12, va="top", ha="left", linespacing=1.35)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def result_cards(
    tumour: dict,
    healthy: dict,
    first_image: np.ndarray,
    follow_image: np.ndarray,
    first_score: int,
    follow_score: int,
) -> None:
    xy = (float(tumour["tum_x_cm"]), float(tumour["tum_y_cm"]))
    diam = float(tumour["tum_diam_cm"])
    who = f"Example: gen3 phantom {tumour['phant_id']}, labelled {diam:g} cm tumour."
    _gui_card(
        first_image,
        first_score,
        "First scan",
        "No earlier healthy scan. Empty chamber removed only.",
        [
            f"Official fair-test score: {first_score}/100",
            who,
            "White dot: brightest peak.",
            "Green cross: labelled position. It is not used to form the image.",
            "This number is the score over every fair first scan, not the confidence of this one picture.",
            "Research result. Not a clinical diagnosis.",
        ],
        xy,
        OUT / "03_gui_first_scan.png",
        NAVY,
    )
    _gui_card(
        follow_image,
        follow_score,
        "Follow-up scan",
        "Same breast, after an earlier healthy scan from the same sitting is subtracted.",
        [
            f"Official fair-test score: {follow_score}/100",
            who,
            f"Subtracted healthy scan {healthy['scan_id']} from the same sitting.",
            "White dot: brightest peak.",
            "Green cross: labelled position. It is not used to form the image.",
            "This number is the score over every fair follow-up, not the confidence of this one picture.",
            "Research result. Not a clinical diagnosis.",
        ],
        xy,
        OUT / "04_gui_followup.png",
        "#1f6f43",
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    scores_figure(summary)
    _gen, fd_path, md_name = next(item for item in GENERATIONS if item[0] == "gen3")
    tumour, healthy = _pick_pair(scan_records("gen3", fd_path.parent / md_name))
    _name, cube = _load_fd_cube(str(fd_path))
    tumour_image = _image(cube[tumour["index"]], cube[tumour["emp_index"]], "gen3", tumour["ant_rad_cm"])
    healthy_image = _image(cube[healthy["index"]], cube[healthy["emp_index"]], "gen3", healthy["ant_rad_cm"])
    del cube
    example_figure(tumour, healthy, tumour_image, healthy_image)
    print(OUT / "01_detection_scores.png")
    print(OUT / "02_gen3_tumour_and_healthy.png")


if __name__ == "__main__":
    main()
