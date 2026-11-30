"""Open the app on a gen3 scan whose image peak sits on the labelled tumour.

Usage (from the project folder):
    python tools/open_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parent.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from PySide6.QtWidgets import QApplication  # noqa: E402

from classification.features import calibrate_empty  # noqa: E402
from classification.predict import LOW_BAND_HZ, recon_config  # noqa: E402
from data_loader.bmid_loader import _load_fd_cube, bmid_frequencies_hz  # noqa: E402
from gui.main_window import MainWindow  # noqa: E402
from gui.styles import apply_app_style  # noqa: E402
from main import _bring_window_to_front  # noqa: E402
from reconstruction.bmid_geometry import remove_rotational_mean  # noqa: E402
from reconstruction.das import das_coherent_from_frequency  # noqa: E402
from reconstruction.reconstruction_manager import (  # noqa: E402
    _build_grid,
    antenna_positions_from_config,
)
from scipy.ndimage import gaussian_filter  # noqa: E402
from tools.build_classification_features import GENERATIONS, scan_records  # noqa: E402


def _pick() -> tuple[Path, dict]:
    _gen, fd_path, md_name = next(item for item in GENERATIONS if item[0] == "gen3")
    records = scan_records("gen3", fd_path.parent / md_name)
    tumour = next(
        row for row in records
        if row["phant_id"] == "A3F2"
        and row["group"] == "tumor"
        and abs(float(row["tum_diam_cm"]) - 3.0) < 1e-6
    )
    return fd_path, tumour


def _localiser(fd_path: Path, record: dict):
    _name, cube = _load_fd_cube(str(fd_path))
    raw = np.asarray(cube[record["index"]], dtype=complex)
    empty = np.asarray(cube[record["emp_index"]], dtype=complex)
    del cube
    cal = remove_rotational_mean(calibrate_empty(raw, empty))
    freqs = bmid_frequencies_hz()
    low = (freqs >= LOW_BAND_HZ[0]) & (freqs <= LOW_BAND_HZ[1])
    config = recon_config("gen3", record["ant_rad_cm"])
    positions = antenna_positions_from_config(cal.shape[1], config)
    grid_x, grid_y = _build_grid(config.x_span, config.y_span, n_x=config.n_x, n_y=config.n_y)
    image = das_coherent_from_frequency(
        cal[low], freqs[low], positions, grid_x, grid_y, wave_speed=config.wave_speed
    )
    smooth = gaussian_filter(image, 1.0)
    iy, ix = np.unravel_index(int(np.argmax(smooth)), smooth.shape)
    peak = (float(grid_x[ix]), float(grid_y[iy]))
    tumour = (float(record["tum_x_cm"]) / 100.0, float(record["tum_y_cm"]) / 100.0)
    miss_cm = float(np.hypot(peak[0] - tumour[0], peak[1] - tumour[1]) * 100.0)
    half = 0.02
    zoom_span = (
        (max(config.x_span[0], peak[0] - half), min(config.x_span[1], peak[0] + half)),
        (max(config.y_span[0], peak[1] - half), min(config.y_span[1], peak[1] + half)),
    )
    zoom_x, zoom_y = _build_grid(zoom_span[0], zoom_span[1], n_x=128, n_y=128)
    zoom = das_coherent_from_frequency(
        cal[low], freqs[low], positions, zoom_x, zoom_y, wave_speed=config.wave_speed
    )
    return image, config.x_span, peak, tumour, miss_cm, zoom, zoom_span[0]


def _apply_gen3_layout(panel) -> None:
    panel.radius_combo.setCurrentText("18 cm")
    panel.speed_combo.setCurrentText("2.1e8 m/s")
    panel.span_combo.setCurrentText("12 cm x 12 cm")
    panel.rotation_combo.setCurrentText("CW")
    panel.angle_offset_combo.setCurrentText("170° (gen3)")
    panel.phase_delay_combo.setCurrentText("On (BMID)")
    panel.arc_combo.setCurrentText("355° (BMID)")
    panel.clutter_combo.setCurrentText("Rotational mean")
    panel.grid_combo.setCurrentText("64x64")


def main() -> int:
    fd_path, record = _pick()
    print(
        f"Demo scan: gen3 {record['phant_id']}, index {record['index']}, "
        f"{float(record['tum_diam_cm']):g} cm at "
        f"({float(record['tum_x_cm']):.2f}, {float(record['tum_y_cm']):.2f}) cm.",
        flush=True,
    )
    image, span, peak, tumour, miss_cm, zoom, zoom_span = _localiser(fd_path, record)
    print(f"Image peak is {miss_cm:.2f} cm from the labelled tumour.", flush=True)

    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("Microwave Imaging Framework")
    apply_app_style(app)
    window = MainWindow()
    window.setWindowTitle(f"Microwave Imaging Framework — gen3 {record['phant_id']}")
    _bring_window_to_front(window)
    window.upload_page.load_dataset_from_path(str(fd_path), scan_index=int(record["index"]))
    panel = window.reconstruction_panel
    _apply_gen3_layout(panel)
    print("Reconstructing. Region #1 will be the box on the labelled tumour.", flush=True)
    panel.on_run_clicked()
    for index in range(panel.content_tabs.count()):
        if panel.content_tabs.tabText(index) == "Compare":
            panel.content_tabs.setCurrentIndex(index)
            break
    window._tabs.setCurrentIndex(2)
    print("GUI open. Compare tab: the tumour box is #1.", flush=True)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
