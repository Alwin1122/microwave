"""Open the real reconstruction window, run one first scan and one follow-up, save the screen.

Usage:
    python tools/capture_gui_results.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "0")
os.environ.setdefault("QT_SCALE_FACTOR", "1")

import numpy as np

PROJECT = Path(__file__).resolve().parent.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from classification.features import calibrate_empty  # noqa: E402
from data_loader.bmid_loader import _load_fd_cube, bmid_frequencies_hz  # noqa: E402
from data_loader.dataset_info import MicrowaveDataset  # noqa: E402
from PySide6.QtWidgets import QApplication, QMainWindow  # noqa: E402
from gui.reconstruction_page import ReconstructionPanel  # noqa: E402
from tools.build_classification_features import GENERATIONS, scan_records  # noqa: E402

OUT = PROJECT / "results" / "slides"


def _pick_pair(records: list[dict]) -> tuple[dict, dict]:
    grouped: dict[str, list[dict]] = {}
    for record in records:
        if record["group"] in ("tumor", "healthy_fib"):
            grouped.setdefault((record["phant_id"], record["n_session"]), []).append(record)
    for key in sorted(grouped, key=lambda item: str(item)):
        rows = grouped[key]
        tumours = [
            row for row in rows
            if row["group"] == "tumor" and row["tum_x_cm"] == row["tum_x_cm"] and 1.5 <= float(row["tum_diam_cm"]) <= 3.0
        ]
        healthy = [row for row in rows if row["group"] == "healthy_fib"]
        if tumours and healthy:
            return tumours[0], healthy[0]
    raise RuntimeError("no gen3 sitting with a tumour and a healthy scan")


def _dataset(name: str, scan: np.ndarray, record: dict, generation_file: Path) -> MicrowaveDataset:
    radius_m = float(record["ant_rad_cm"]) / 100.0
    meta = {
        "dataset_family": "UM-BMID",
        "bmid_has_tumor": record["group"] == "tumor",
        "antenna_radius_m": radius_m,
        "wave_speed_m_per_s": 2.1e8,
        "reconstruction_x_span_m": (-0.06, 0.06),
        "reconstruction_y_span_m": (-0.06, 0.06),
    }
    if record["group"] == "tumor":
        meta["tumor_x_m"] = float(record["tum_x_cm"]) / 100.0
        meta["tumor_y_m"] = float(record["tum_y_cm"]) / 100.0
    return MicrowaveDataset(
        file_path=str(generation_file),
        file_name=name,
        file_type="MATLAB",
        frequencies=bmid_frequencies_hz(),
        s_parameters=np.asarray(scan, dtype=complex),
        n_ports=int(scan.shape[1]),
        metadata=meta,
    )


def _grab(window: QMainWindow, panel: ReconstructionPanel, dataset: MicrowaveDataset, case: str, path: Path) -> None:
    panel._set_official_case(case)
    panel.set_dataset(dataset)
    panel.clutter_combo.setCurrentText("Rotational mean")
    panel.radius_combo.setCurrentText("18 cm")
    panel.speed_combo.setCurrentText("2.1e8 m/s")
    panel.span_combo.setCurrentText("12 cm x 12 cm")
    panel.grid_combo.setCurrentText("64x64")
    panel.content_tabs.setCurrentIndex(0)
    panel.on_run_clicked()
    window.resize(980, 860)
    figure = panel.selected_figure
    figure.set_size_inches(7.4, 6.2)
    if figure.axes:
        figure.axes[0].set_anchor("C")
        figure.subplots_adjust(left=0.10, right=0.90, top=0.90, bottom=0.10)
    panel.selected_canvas.draw()
    window.repaint()
    QApplication.processEvents()
    window.grab().save(str(path))
    print(path, flush=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    _gen, fd_path, md_name = next(item for item in GENERATIONS if item[0] == "gen3")
    tumour, healthy = _pick_pair(scan_records("gen3", fd_path.parent / md_name))
    _name, cube = _load_fd_cube(str(fd_path))
    tumour_cal = calibrate_empty(cube[tumour["index"]], cube[tumour["emp_index"]])
    healthy_cal = calibrate_empty(cube[healthy["index"]], cube[healthy["emp_index"]])
    follow = tumour_cal - healthy_cal
    del cube

    app = QApplication.instance() or QApplication(sys.argv)
    panel = ReconstructionPanel()
    window = QMainWindow()
    window.setWindowTitle("Microwave Imaging Framework")
    window.setCentralWidget(panel)
    window.resize(1280, 900)
    window.show()
    app.processEvents()

    _grab(
        window,
        panel,
        _dataset(f"gen3 first scan {tumour['phant_id']}", tumour_cal, tumour, fd_path),
        "first",
        OUT / "gui_first_scan.png",
    )
    _grab(
        window,
        panel,
        _dataset(f"gen3 follow-up {tumour['phant_id']}", follow, tumour, fd_path),
        "followup",
        OUT / "gui_followup.png",
    )
    window.close()


if __name__ == "__main__":
    main()
