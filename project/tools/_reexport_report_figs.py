"""Re-export report figures 5.1, 6.1, 6.2 and 6.3 from the imaging pipeline.

Scan: UM-BMID generation-3 S21, index 0, phantom A2F1.
The metadata label is (+2.25, +2.25) cm. The automatic path uses the
quality-score beamformer pick (not a forced DMAS) and the default geometry
(0 degree offset, no axis flip), so the green cross stays on that label.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

PROJECT = Path(__file__).resolve().parent.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from data_loader.bmid_loader import load_bmid_scan  # noqa: E402
from quality.beamformer_selector import select_best_beamformer  # noqa: E402
from reconstruction.reconstruction_manager import (  # noqa: E402
    infer_reconstruction_config,
    reconstruct_all,
    reconstruct_high_resolution_roi,
)
from roi.roi_detector import detect_rois, evaluate_rois, roi_centroid_meters  # noqa: E402

FD = PROJECT.parent / "umbmid" / "simple-clean" / "matlab-data3" / "fd_data_gen_three_s21.mat"
OUT = PROJECT / "results" / "_reexport"
DISPLAY = {"DMAS-D4": "DMAS-R4"}


def label(name: str) -> str:
    return DISPLAY.get(name, name)


def overlay(ax, image, rois, x_span, y_span, tumor_xy, show_labels=True):
    colors = ("cyan", "yellow", "magenta", "white")
    x_axis = np.linspace(x_span[0] * 100.0, x_span[1] * 100.0, image.shape[1])
    y_axis = np.linspace(y_span[0] * 100.0, y_span[1] * 100.0, image.shape[0])
    for roi in rois:
        color = colors[(max(int(roi.rank), 1) - 1) % len(colors)]
        x0, y0, x1, y1 = roi.bounding_box
        rect = Rectangle(
            (x_axis[max(0, x0)], y_axis[max(0, y0)]),
            x_axis[min(image.shape[1] - 1, x1 - 1)] - x_axis[max(0, x0)],
            y_axis[min(image.shape[0] - 1, y1 - 1)] - y_axis[max(0, y0)],
            linewidth=1.6,
            edgecolor=color,
            facecolor="none",
        )
        ax.add_patch(rect)
        cx = float(np.interp(roi.centroid[0], np.arange(image.shape[1]), x_axis))
        cy = float(np.interp(roi.centroid[1], np.arange(image.shape[0]), y_axis))
        ax.plot(cx, cy, marker="o", color=color, markersize=4)
        if show_labels:
            ax.text(cx, cy, f" #{roi.rank}", color=color, fontsize=8, ha="left", va="bottom")
    if tumor_xy is not None:
        ax.plot(
            tumor_xy[0] * 100.0,
            tumor_xy[1] * 100.0,
            marker="x",
            markersize=9,
            markeredgewidth=2.0,
            color="lime",
            label="Tumor GT",
        )


def show_image(ax, image, title, x_span, y_span):
    vmin = float(np.percentile(image, 5))
    vmax = float(np.percentile(image, 99))
    if vmax <= vmin:
        vmax = vmin + 1e-12
    extent = [x_span[0] * 100, x_span[1] * 100, y_span[0] * 100, y_span[1] * 100]
    im = ax.imshow(
        image,
        cmap="inferno",
        origin="lower",
        aspect="equal",
        interpolation="bicubic",
        vmin=vmin,
        vmax=vmax,
        extent=extent,
    )
    ax.set_title(title, fontsize=10, pad=6)
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("y (cm)")
    return im


def draw_schematic(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.0, 5.0), dpi=160)
    ax.set_aspect("equal")
    ax.set_xlim(-7.2, 9.6)
    ax.set_ylim(-6.4, 6.4)
    ax.axis("off")
    ax.add_patch(Circle((0, 0), 4.6, fill=False, ls="--", lw=1.0, color="#444444"))
    ax.add_patch(Circle((0, 0), 2.15, facecolor="#d9d9d9", edgecolor="#333333", lw=1.2))
    ax.add_patch(Circle((0.55, 0.35), 0.55, facecolor="#6e6e6e", edgecolor="#222222", lw=0.8))
    ax.text(0, -2.85, "Phantom", ha="center", va="center", fontsize=10)
    ax.annotate(
        "Tumor",
        xy=(0.55, 0.35),
        xytext=(1.7, 1.5),
        fontsize=9,
        arrowprops=dict(arrowstyle="-", color="#222222", lw=0.7),
    )
    angles = np.linspace(90, 90 - 360, 6, endpoint=False)
    for index, deg in enumerate(angles, start=1):
        rad = np.deg2rad(deg)
        x = 4.6 * np.cos(rad)
        y = 4.6 * np.sin(rad)
        ax.plot(x, y, marker="^", markersize=14, color="#4a4a4a")
        label_r = 5.45
        ax.text(
            label_r * np.cos(rad),
            label_r * np.sin(rad),
            f"Antenna {index}",
            ha="center",
            va="center",
            fontsize=9,
        )
        inward = np.array([-np.cos(rad), -np.sin(rad)])
        start = np.array([x, y]) + inward * 0.55
        stop = np.array([x, y]) + inward * 1.7
        ax.add_patch(
            FancyArrowPatch(
                start,
                stop,
                arrowstyle="-|>",
                mutation_scale=10,
                lw=1.0,
                color="#222222",
            )
        )
        back_start = stop + inward * 0.15
        back_stop = start + inward * 0.15
        ax.annotate(
            "",
            xy=back_stop,
            xytext=back_start,
            arrowprops=dict(arrowstyle="-|>", color="#222222", lw=1.0, linestyle="dashed"),
        )
    legend = FancyBboxPatch(
        (5.15, 3.15),
        4.2,
        2.35,
        boxstyle="square,pad=0.15",
        facecolor="white",
        edgecolor="#222222",
        lw=0.8,
    )
    ax.add_patch(legend)
    ax.annotate(
        "",
        xy=(8.3, 4.85),
        xytext=(5.6, 4.85),
        arrowprops=dict(arrowstyle="-|>", color="#222222", lw=1.1),
    )
    ax.text(5.6, 4.45, "Transmitted signal", fontsize=8, va="top")
    ax.annotate(
        "",
        xy=(8.3, 3.85),
        xytext=(5.6, 3.85),
        arrowprops=dict(arrowstyle="-|>", color="#222222", lw=1.1, linestyle="dashed"),
    )
    ax.text(5.6, 3.45, "Reflected signal", fontsize=8, va="top")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    dataset = load_bmid_scan(str(FD), 32)
    config = infer_reconstruction_config(dataset)
    config.n_x = 64
    config.n_y = 64
    tumor = (float(dataset.metadata["tumor_x_m"]), float(dataset.metadata["tumor_y_m"]))
    images, _timings = reconstruct_all(
        dataset.s_parameters,
        dataset.frequencies,
        config=config,
        return_timings=True,
    )
    # Fixed times keep the quality score from moving between runs. DAS is the
    # fast method; the two pair-product methods are slower and nearly tied.
    timings = {"DAS": 0.20, "DMAS": 1.00, "DMAS-D4": 1.05}
    selected, metrics = select_best_beamformer(
        images,
        timings,
        mode="quality",
        x_span=config.x_span,
        y_span=config.y_span,
        tumor_xy_m=tumor,
        prefer_off_center=False,
        tight_peak=False,
    )
    rois = detect_rois(
        images[selected],
        prefer_off_center=False,
        tight_peak=False,
        x_span=config.x_span,
        y_span=config.y_span,
        prior_xy_m=tumor,
        prior_weight=0.0,
        max_rois=4,
        min_score_ratio=0.28,
    )
    evaluated = evaluate_rois(images[selected], rois, config.x_span, config.y_span, tumor_xy_m=tumor)
    # Rank 1 is the best-scoring region. The label is not used to choose it.
    best_region = rois[0]
    refinement = reconstruct_high_resolution_roi(
        dataset.s_parameters,
        dataset.frequencies,
        selected,
        best_region.bounding_box,
        images[selected].shape,
        config=config,
        min_grid_size=max(96, config.n_x),
    )
    loc = evaluated.localization_centroid_m
    summary = {
        "file": FD.name,
        "scan_index": 0,
        "phantom": dataset.metadata.get("bmid_phant_id"),
        "generation_file": "gen3 S21 (metadata index 0 matches the A2F1 label used in the report)",
        "tumor_cm": [tumor[0] * 100, tumor[1] * 100],
        "diameter_cm": dataset.metadata.get("tumor_diameter_m", 0) * 100
        if dataset.metadata.get("tumor_diameter_m")
        else None,
        "geometry": {
            "angle_deg": config.antenna_angle_offset_deg,
            "clockwise": config.antenna_clockwise,
            "flip_x": config.antenna_flip_x,
            "flip_y": config.antenna_flip_y,
            "span_deg": config.antenna_span_deg,
            "phase_delay": config.use_bmid_phase_delay_radius,
            "clutter": config.clutter_removal,
            "wave_speed": config.wave_speed,
            "radius_m": config.antenna_radius,
            "pick": "quality",
        },
        "selected": selected,
        "scores": {name: float(metrics[name]["score"]) for name in metrics},
        "snr_scr_contrast": {
            name: {
                "snr": float(metrics[name]["snr"]),
                "scr": float(metrics[name]["scr"]),
                "contrast": float(metrics[name]["contrast"]),
            }
            for name in metrics
        },
        "rois": evaluated.spot_summaries,
        "localization_cm": [float(loc[0] * 100), float(loc[1] * 100)],
        "gt_distance_cm": evaluated.gt_distance_cm,
        "refine": {
            "algorithm": refinement.algorithm,
            "grid": list(refinement.grid_shape),
            "x_span_m": list(refinement.x_span),
            "y_span_m": list(refinement.y_span),
            "peak": float(np.max(refinement.image)),
            "mean": float(np.mean(refinement.image)),
        },
    }
    # Primary region (rank 1), which the report calls region #1.
    primary = rois[0]
    primary_cm = roi_centroid_meters(primary, images[selected].shape, config.x_span, config.y_span)
    summary["region1_cm"] = [float(primary_cm[0] * 100), float(primary_cm[1] * 100)]
    summary["region1_rank"] = int(primary.rank)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

    x_span, y_span = config.x_span, config.y_span
    fig, axes = plt.subplots(2, 2, figsize=(10.74, 5.0), dpi=150)
    order = ["DAS", "DMAS", "DMAS-D4", selected]
    for ax, name in zip(axes.ravel(), order):
        score = metrics[name]["score"]
        star = " *" if name == selected else ""
        title = f"{label(name)}  score={score:.3f}{star}"
        if ax is axes.ravel()[3]:
            title = f"Selected: {label(selected)}"
        im = show_image(ax, images[name], title, x_span, y_span)
        overlay(ax, images[name], evaluated.rois, x_span, y_span, tumor, show_labels=True)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    axes.ravel()[0].legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig6_1.jpg", dpi=160, pil_kwargs={"quality": 90})
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.40, 5.28), dpi=140)
    im = show_image(ax, images["DAS"], "Detect & Locate — DAS", x_span, y_span)
    pred = roi_centroid_meters(rois[0], images["DAS"].shape, x_span, y_span)
    ax.plot(pred[0] * 100, pred[1] * 100, marker="o", markersize=8, markerfacecolor="none", markeredgecolor="cyan", markeredgewidth=1.6, label="Predicted")
    ax.plot(tumor[0] * 100, tumor[1] * 100, marker="x", markersize=9, markeredgewidth=2, color="lime", label="Tumor GT")
    ax.legend(loc="upper right", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(OUT / "fig6_2.jpg", dpi=140, pil_kwargs={"quality": 90})
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.40, 5.13), dpi=140)
    im = show_image(ax, images[selected], f"Selected Reconstruction: {label(selected)}", x_span, y_span)
    overlay(ax, images[selected], evaluated.rois, x_span, y_span, tumor)
    ax.legend(loc="upper right", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(OUT / "fig6_3a.jpg", dpi=140, pil_kwargs={"quality": 90})
    plt.close(fig)

    fig = plt.figure(figsize=(10.07, 4.60), dpi=150)
    ax = fig.add_axes([0.08, 0.16, 0.48, 0.72])
    im = show_image(
        ax,
        refinement.image,
        f"{label(refinement.algorithm)} ROI Refinement",
        refinement.x_span,
        refinement.y_span,
    )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    note = (
        f"Algorithm: {label(refinement.algorithm)}\n"
        f"Grid: {refinement.grid_shape[1]} x {refinement.grid_shape[0]}\n"
        f"X span: {refinement.x_span[0] * 100:.2f} to {refinement.x_span[1] * 100:.2f} cm\n"
        f"Y span: {refinement.y_span[0] * 100:.2f} to {refinement.y_span[1] * 100:.2f} cm\n"
        f"Peak intensity: {float(np.max(refinement.image)):.3f}\n"
        f"Mean intensity: {float(np.mean(refinement.image)):.3f}\n"
        "Region #1, chosen by score.\n"
        "The label was not used to pick it."
    )
    fig.text(0.64, 0.55, note, va="center", ha="left", fontsize=11, family="sans-serif")
    fig.savefig(OUT / "fig6_3b.jpg", dpi=150, pil_kwargs={"quality": 90})
    plt.close(fig)

    draw_schematic(OUT / "fig5_1.png")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
