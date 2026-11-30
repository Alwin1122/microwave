"""
gui/main_window.py

Purpose:
    Top-level PySide6 application window. Hosts Module 1's UploadPage and
    Module 2's preprocessing controls (Run Preprocessing button, progress
    bar, status log, signal plots, processing summary) in a tabbed layout.

Input:
    None directly; wires together UploadPage's `dataset_loaded` signal
    with the Module 2 preprocessing pipeline.

Output:
    A QMainWindow ready to be shown by main.py.

Description:
    Module 2's controls are intentionally implemented in this file (rather
    than a separate gui/preprocessing_page.py) to match the project's
    specified GUI file layout (gui/main_window.py, gui/upload_page.py),
    while still keeping all preprocessing *logic* in the preprocessing/
    package — this widget only orchestrates calls into
    preprocessing.preprocessing_pipeline.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from automation.reports import pick_showcase_result
from data_loader.dataset_info import MicrowaveDataset
from data_loader.loader import load_dataset
from gui.reconstruction_page import ReconstructionPanel
from gui.styles import set_mode_banner, set_page_title, set_primary_button
from gui.upload_page import UploadPage
from preprocessing.handover_export import export_module3_handover
from preprocessing.preprocessing_pipeline import (
    PreprocessingConfig,
    PreprocessingResult,
    run_preprocessing_pipeline,
)
from reconstruction.ifft import frequency_to_time, time_axis_seconds
from gui.module2_step_plots import STEP_TITLES as MODULE2_STEP_TITLES, plot_module2_step
from gui.plotting import finish_figure, make_gui_figure, plot_complex_matrix, plot_freq_to_time, show_message
from utils.exceptions import MicrowaveFrameworkError
from utils.logger import StatusLog, get_logger
from utils.session_report import SessionReportContext, write_session_report

logger = get_logger(__name__)


class PreprocessingWorker(QThread):
    """
    Purpose:
        Run the (potentially slow) preprocessing pipeline on a background
        thread so the GUI stays responsive and the progress bar updates
        smoothly.
    """

    progress_updated = Signal(int, str)
    finished_ok = Signal(object)  # PreprocessingResult
    failed = Signal(str)

    def __init__(self, dataset: MicrowaveDataset, config: PreprocessingConfig) -> None:
        super().__init__()
        self.dataset = dataset
        self.config = config

    def run(self) -> None:
        try:
            result = run_preprocessing_pipeline(
                self.dataset,
                self.config,
                progress_callback=lambda pct, msg: self.progress_updated.emit(pct, msg),
            )
            self.finished_ok.emit(result)
        except MicrowaveFrameworkError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Unexpected error in preprocessing worker")
            self.failed.emit(f"Unexpected error: {exc}")


class PreprocessingPanel(QWidget):
    """
    Purpose:
        Module 2 GUI panel: pipeline configuration controls, Run button,
        progress bar, status log, comparison/frequency-response plots, and
        the processing summary table.
    """

    preprocessing_completed = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.dataset: MicrowaveDataset | None = None
        self.repeated_measurement_paths: list[str] = []
        self.reference_dataset_path: str | None = None
        self.status_log = StatusLog()
        self.worker: PreprocessingWorker | None = None
        self.last_result: PreprocessingResult | None = None
        self._build_ui()

    # ------------------------------------------------------------------ #
    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(12)

        header = QHBoxLayout()
        title_col = QVBoxLayout()
        title = QLabel()
        set_page_title(title, "Preprocessing")
        title_col.addWidget(title)
        self.mode_banner = QLabel()
        set_mode_banner(
            self.mode_banner,
            "info",
            "Load a dataset in Module 1 to begin.",
        )
        title_col.addWidget(self.mode_banner)
        header.addLayout(title_col, stretch=1)

        self.preset_bmid_button = QPushButton("BMID pass-through")
        self.preset_bmid_button.setToolTip("All cleaning stages off — for already-clean BMID data.")
        self.preset_bmid_button.clicked.connect(self._apply_bmid_passthrough_preset)
        header.addWidget(self.preset_bmid_button)

        self.preset_s2p_button = QPushButton(".s2p defaults")
        self.preset_s2p_button.setToolTip("Mild Savitzky–Golay + Week 3 for Touchstone S21.")
        self.preset_s2p_button.clicked.connect(self._apply_s2p_brief_preset)
        header.addWidget(self.preset_s2p_button)

        self.run_button = QPushButton("Run")
        set_primary_button(self.run_button)
        self.run_button.clicked.connect(self.on_run_clicked)
        self.run_button.setEnabled(False)
        header.addWidget(self.run_button)

        self.export_button = QPushButton("Export")
        self.export_button.clicked.connect(self.on_export_handoff_clicked)
        self.export_button.setEnabled(False)
        header.addWidget(self.export_button)
        layout.addLayout(header)

        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        layout.addWidget(self.progress_bar)

        self.workspace_tabs = QTabWidget()
        layout.addWidget(self.workspace_tabs, stretch=1)

        # --- Plots (default) ---
        plots_page = QWidget()
        plots_layout = QVBoxLayout(plots_page)
        plots_layout.setContentsMargins(4, 12, 4, 4)
        self.figure = make_gui_figure(8.5, 6.2)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumHeight(420)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        plots_layout.addWidget(self.canvas)
        self.workspace_tabs.addTab(plots_page, "Plots")

        stages_page = QWidget()
        stages_layout = QHBoxLayout(stages_page)
        stages_layout.setContentsMargins(4, 12, 4, 4)
        stages_side = QVBoxLayout()
        stages_side.addWidget(QLabel("Click a step to inspect Real / Imag / |S|"))
        self.stage_list = QListWidget()
        self.stage_list.currentTextChanged.connect(self._on_stage_selected)
        stages_side.addWidget(self.stage_list)
        stages_layout.addLayout(stages_side, stretch=1)
        self.stages_figure = make_gui_figure(8.5, 6.2)
        self.stages_canvas = FigureCanvasQTAgg(self.stages_figure)
        self.stages_canvas.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        stages_layout.addWidget(self.stages_canvas, stretch=3)
        self.workspace_tabs.addTab(stages_page, "Stages")

        steps_page = QWidget()
        steps_layout = QHBoxLayout(steps_page)
        steps_layout.setContentsMargins(4, 12, 4, 4)
        steps_side = QVBoxLayout()
        steps_side.addWidget(QLabel("Module 2 brief: click a step (1–16)"))
        self.step_list = QListWidget()
        self.step_list.addItems(MODULE2_STEP_TITLES)
        self.step_list.currentRowChanged.connect(self._on_module2_step_selected)
        steps_side.addWidget(self.step_list)
        steps_layout.addLayout(steps_side, stretch=1)
        self.steps_figure = make_gui_figure(8.5, 6.2)
        self.steps_canvas = FigureCanvasQTAgg(self.steps_figure)
        self.steps_canvas.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        steps_layout.addWidget(self.steps_canvas, stretch=3)
        self.workspace_tabs.addTab(steps_page, "Module 2 Steps")

        # --- Settings ---
        settings_page = QWidget()
        settings_page.setAutoFillBackground(True)
        settings_outer = QVBoxLayout(settings_page)
        settings_outer.setContentsMargins(8, 16, 8, 8)
        settings_scroll = QScrollArea()
        settings_scroll.setWidgetResizable(True)
        settings_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        settings_scroll.setAutoFillBackground(True)
        settings_host = QWidget()
        settings_host.setAutoFillBackground(True)
        settings_host.setStyleSheet("background-color: #ffffff; color: #0f172a;")
        settings_layout = QVBoxLayout(settings_host)
        settings_layout.setSpacing(16)

        basics = QGroupBox("Cleaning stages")
        basics_form = QFormLayout()
        basics_form.setSpacing(10)
        basics_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        self.filter_combo = QComboBox()
        self.filter_combo.addItems(
            ["none", "savgol", "gaussian", "median", "moving_average", "butterworth"]
        )
        basics_form.addRow("Noise filter", self.filter_combo)
        self.calibration_combo = QComboBox()
        self.calibration_combo.addItems(["none", "self"])
        basics_form.addRow("Calibration", self.calibration_combo)
        self.normalization_combo = QComboBox()
        self.normalization_combo.addItems(["none", "global_max", "max", "minmax", "zscore"])
        self.normalization_combo.setToolTip(
            "global_max: one scale for all channels (keeps relative amplitude). "
            "max / minmax / zscore: per channel — erase amplitude differences between antennas."
        )
        basics_form.addRow("Normalization", self.normalization_combo)
        self.background_combo = QComboBox()
        self.background_combo.addItems(["disabled", "enabled"])
        basics_form.addRow("Background subtract", self.background_combo)
        self.artifact_combo = QComboBox()
        self.artifact_combo.addItems(["none", "hybrid", "svd", "background"])
        basics_form.addRow("Artifact suppression", self.artifact_combo)
        basics.setLayout(basics_form)
        settings_layout.addWidget(basics)

        s21 = QGroupBox("Touchstone .s2p options")
        s21_form = QFormLayout()
        s21_form.setSpacing(10)
        self.spike_combo = QComboBox()
        self.spike_combo.addItems(["hampel", "median", "local"])
        s21_form.addRow("Spike detection", self.spike_combo)
        self.week3_combo = QComboBox()
        self.week3_combo.addItems(["enabled", "disabled"])
        s21_form.addRow("Week 3 time-domain", self.week3_combo)

        aux = QVBoxLayout()
        aux.setSpacing(8)
        self.repeated_button = QPushButton("Select repeated .s2p files…")
        self.repeated_button.clicked.connect(self._select_repeated_measurements)
        aux.addWidget(self.repeated_button)
        self.repeated_label = QLabel("None selected")
        self.repeated_label.setObjectName("hintLabel")
        self.repeated_label.setWordWrap(True)
        aux.addWidget(self.repeated_label)
        self.reference_button = QPushButton("Select reference .s2p…")
        self.reference_button.clicked.connect(self._select_reference_dataset)
        aux.addWidget(self.reference_button)
        self.reference_label = QLabel("None selected")
        self.reference_label.setObjectName("hintLabel")
        self.reference_label.setWordWrap(True)
        aux.addWidget(self.reference_label)
        self.touchstone_hint_label = QLabel("These controls apply only to .s2p datasets.")
        self.touchstone_hint_label.setObjectName("hintLabel")
        self.touchstone_hint_label.setWordWrap(True)
        aux.addWidget(self.touchstone_hint_label)
        s21_form.addRow("Auxiliary files", aux)
        s21.setLayout(s21_form)
        settings_layout.addWidget(s21)
        settings_layout.addStretch(1)

        settings_scroll.setWidget(settings_host)
        settings_outer.addWidget(settings_scroll)
        self.workspace_tabs.addTab(settings_page, "Settings")

        # --- Results ---
        results_page = QWidget()
        results_layout = QHBoxLayout(results_page)
        results_layout.setContentsMargins(8, 16, 8, 8)
        results_layout.setSpacing(16)

        summary_col = QVBoxLayout()
        summary_title = QLabel("Summary")
        summary_title.setStyleSheet("font-weight: 600;")
        summary_col.addWidget(summary_title)
        self.summary_table = QTableWidget(0, 2)
        self.summary_table.setHorizontalHeaderLabels(["Metric", "Value"])
        self.summary_table.horizontalHeader().setStretchLastSection(True)
        self.summary_table.verticalHeader().setVisible(False)
        self.summary_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.summary_table.setAlternatingRowColors(True)
        summary_col.addWidget(self.summary_table)
        results_layout.addLayout(summary_col, stretch=1)

        log_col = QVBoxLayout()
        log_title = QLabel("Log")
        log_title.setStyleSheet("font-weight: 600;")
        log_col.addWidget(log_title)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(500)
        log_col.addWidget(self.log_view)
        results_layout.addLayout(log_col, stretch=1)

        self.workspace_tabs.addTab(results_page, "Results")
        self.workspace_tabs.setCurrentIndex(0)

    # ------------------------------------------------------------------ #
    def _log(self, message: str, level: str = "INFO") -> None:
        line = self.status_log.add(message, level)
        self.log_view.appendPlainText(line)

    def set_dataset(self, dataset: MicrowaveDataset) -> None:
        """
        Purpose:
            Receive a newly loaded dataset from Module 1 (via the
            dataset_loaded signal) and enable the Run Preprocessing
            button.
        Input:
            dataset (MicrowaveDataset)
        Output:
            None.
        """
        self.dataset = dataset
        self.run_button.setEnabled(True)
        self._reset_auxiliary_inputs()
        self._update_auxiliary_controls()
        self._update_mode_banner_and_presets()
        self._log(f"Dataset '{dataset.file_name}' ready for preprocessing.")

    def _is_bmid_dataset(self) -> bool:
        if self.dataset is None:
            return False
        meta = self.dataset.metadata or {}
        return meta.get("dataset_family") == "UM-BMID"

    def _apply_bmid_passthrough_preset(self) -> None:
        self.filter_combo.setCurrentText("none")
        self.calibration_combo.setCurrentText("none")
        self.normalization_combo.setCurrentText("none")
        self.background_combo.setCurrentText("disabled")
        self.artifact_combo.setCurrentText("none")
        self.week3_combo.setCurrentText("disabled")
        self._log("Applied BMID pass-through preset (all cleaning stages off).")

    def _apply_s2p_brief_preset(self) -> None:
        self.filter_combo.setCurrentText("savgol")
        self.calibration_combo.setCurrentText("none")
        self.normalization_combo.setCurrentText("none")
        self.background_combo.setCurrentText("disabled")
        self.artifact_combo.setCurrentText("none")
        self.spike_combo.setCurrentText("hampel")
        self.week3_combo.setCurrentText("enabled")
        self._log("Applied .s2p brief defaults (mild Savitzky–Golay + Week 3).")

    def _update_mode_banner_and_presets(self) -> None:
        if self.dataset is None:
            return
        if self._is_touchstone_s2p_dataset():
            set_mode_banner(
                self.mode_banner,
                "s2p",
                "Touchstone .s2p — use Settings for filter / Week 3, then Run.",
            )
            self._apply_s2p_brief_preset()
        elif self._is_bmid_dataset():
            set_mode_banner(
                self.mode_banner,
                "bmid",
                "UM-BMID — pass-through recommended (data already cleaned).",
            )
            self._apply_bmid_passthrough_preset()
        else:
            set_mode_banner(
                self.mode_banner,
                "info",
                "General dataset — adjust Settings as needed, or use BMID pass-through if already clean.",
            )

    def _is_touchstone_s2p_dataset(self) -> bool:
        return self.dataset is not None and self.dataset.file_path.lower().endswith(
            ".s2p"
        )

    def _reset_auxiliary_inputs(self) -> None:
        self.repeated_measurement_paths = []
        self.reference_dataset_path = None
        self.repeated_label.setText("No repeated files selected.")
        self.reference_label.setText("No reference file selected.")

    def _update_auxiliary_controls(self) -> None:
        enabled = self._is_touchstone_s2p_dataset()
        self.repeated_button.setEnabled(enabled)
        self.reference_button.setEnabled(enabled)
        self.spike_combo.setEnabled(enabled)
        self.touchstone_hint_label.setVisible(True)
        if enabled:
            self.touchstone_hint_label.setText(
                "Optional .s2p auxiliary inputs: select repeated measurements for complex averaging and a matching reference for complex subtraction."
            )
        else:
            self.touchstone_hint_label.setText(
                "Repeated-measurement averaging and reference subtraction are available for Touchstone .s2p datasets only."
            )

    def _select_repeated_measurements(self) -> None:
        if not self._is_touchstone_s2p_dataset():
            return

        start_dir = (
            self.dataset.file_path.rsplit("\\", 1)[0]
            if self.dataset is not None and "\\" in self.dataset.file_path
            else ""
        )
        file_paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Repeated Touchstone Measurements",
            start_dir,
            "Touchstone S2P Files (*.s2p)",
        )
        if not file_paths:
            return

        current_path = self.dataset.file_path if self.dataset is not None else None
        self.repeated_measurement_paths = [
            path for path in file_paths if path != current_path
        ]
        self.repeated_label.setText(
            f"{len(self.repeated_measurement_paths)} repeated file(s) selected."
        )
        self._log(
            f"Selected {len(self.repeated_measurement_paths)} repeated .s2p file(s) for averaging."
        )

    def _select_reference_dataset(self) -> None:
        if not self._is_touchstone_s2p_dataset():
            return

        start_dir = (
            self.dataset.file_path.rsplit("\\", 1)[0]
            if self.dataset is not None and "\\" in self.dataset.file_path
            else ""
        )
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Reference Touchstone Measurement",
            start_dir,
            "Touchstone S2P Files (*.s2p)",
        )
        if not file_path:
            return

        if self.dataset is not None and file_path == self.dataset.file_path:
            QMessageBox.warning(
                self,
                "Invalid Reference",
                "Select a different .s2p file as the reference dataset.",
            )
            return

        self.reference_dataset_path = file_path
        self.reference_label.setText(file_path.split("\\")[-1])
        self._log(f"Selected reference .s2p file: {file_path}")

    def _load_auxiliary_datasets(
        self,
    ) -> tuple[list[MicrowaveDataset] | None, MicrowaveDataset | None]:
        if not self._is_touchstone_s2p_dataset():
            return None, None

        repeated_datasets: list[MicrowaveDataset] = []
        for path in self.repeated_measurement_paths:
            repeated_datasets.append(load_dataset(path))

        reference_dataset = (
            load_dataset(self.reference_dataset_path)
            if self.reference_dataset_path
            else None
        )
        return repeated_datasets or None, reference_dataset

    def on_run_clicked(self) -> None:
        """
        Purpose:
            Build a PreprocessingConfig from the current GUI controls and
            launch the pipeline on a background thread.
        Input:
            None (triggered by Qt signal).
        Output:
            None. Side effects: disables Run button, starts worker thread.
        """
        if self.dataset is None:
            QMessageBox.warning(
                self, "No Dataset", "Please load a dataset in Module 1 first."
            )
            return

        try:
            repeated_measurements, reference_dataset = self._load_auxiliary_datasets()
        except MicrowaveFrameworkError as exc:
            self._log(f"Failed to load auxiliary Touchstone dataset: {exc}", "ERROR")
            QMessageBox.critical(self, "Auxiliary Dataset Error", str(exc))
            return
        except FileNotFoundError as exc:
            self._log(str(exc), "ERROR")
            QMessageBox.critical(self, "Auxiliary Dataset Error", str(exc))
            return

        config = PreprocessingConfig(
            filter_method=self.filter_combo.currentText(),
            calibration_method=self.calibration_combo.currentText(),
            normalization_method=self.normalization_combo.currentText(),
            do_background_subtraction=(
                self.background_combo.currentText() == "enabled"
            ),
            artifact_method=self.artifact_combo.currentText(),
            repeated_measurements=repeated_measurements,
            reference_dataset=reference_dataset,
            spike_detection_method=self.spike_combo.currentText(),
            enable_week3=(self.week3_combo.currentText() == "enabled"),
        )

        self.run_button.setEnabled(False)
        self.progress_bar.setValue(0)
        self._log("Starting preprocessing pipeline...")

        self.worker = PreprocessingWorker(self.dataset, config)
        self.worker.progress_updated.connect(self._on_progress)
        self.worker.finished_ok.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        self.worker.start()

    def _on_progress(self, percent: int, message: str) -> None:
        self.progress_bar.setValue(percent)
        self._log(message)

    def _on_failed(self, message: str) -> None:
        self._log(f"Preprocessing failed: {message}", "ERROR")
        QMessageBox.critical(self, "Preprocessing Error", message)
        self.run_button.setEnabled(True)

    def _on_finished(self, result: PreprocessingResult) -> None:
        self.last_result = result
        self._log("Preprocessing completed successfully.", "SUCCESS")
        if result.validation_report is not None:
            if result.validation_report.averaging_performed:
                self._log(
                    "Complex averaging was applied using the selected repeated .s2p measurements."
                )
            if result.validation_report.reference_subtraction_performed:
                self._log(
                    "Complex reference subtraction was applied using the selected reference .s2p measurement."
                )
        if result.week3_result is not None:
            self._log(
                f"Week 3 time-domain ready (Δt={result.week3_result.delta_t_s:.3e} s, "
                f"N={result.week3_result.time_s.shape[0]})."
            )
        self._populate_summary(result)
        self._plot_result(result)
        self._load_stage_list(result)
        self._on_module2_step_selected(max(self.step_list.currentRow(), 0))
        self.workspace_tabs.setCurrentIndex(1)
        self.run_button.setEnabled(True)
        self.export_button.setEnabled(True)
        self.preprocessing_completed.emit(result)

    def on_export_handoff_clicked(self) -> None:
        if self.last_result is None:
            QMessageBox.warning(
                self,
                "No Result",
                "Run preprocessing before exporting the Module 3 handoff.",
            )
            return

        default_name = "module3_handoff.mat"
        if self.dataset is not None:
            stem = os.path.splitext(os.path.basename(self.dataset.file_name))[0]
            default_name = f"{stem}_module3_handoff.mat"

        mat_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Module 3 Handoff (.mat)",
            os.path.join("results", default_name),
            "MATLAB Files (*.mat)",
        )
        if not mat_path:
            return

        csv_path = os.path.splitext(mat_path)[0] + ".csv"
        try:
            written = export_module3_handover(
                self.last_result, mat_path, csv_path=csv_path
            )
            self._log(
                f"Exported Module 3 handoff: {written} (+ CSV, validation plots, JSON report "
                "with parameters, checks and code version)"
            )
            QMessageBox.information(
                self,
                "Export Complete",
                f"Wrote:\n{written}\n{csv_path}\n{os.path.splitext(mat_path)[0]}.json",
            )
        except Exception as exc:
            self._log(f"Handoff export failed: {exc}", "ERROR")
            QMessageBox.critical(self, "Export Error", str(exc))

    def _populate_summary(self, result: PreprocessingResult) -> None:
        info = result.quality_report.to_display_dict()
        if result.validation_report is not None:
            info.update(result.validation_report.to_display_dict())
        if result.week3_result is not None:
            info.update(result.week3_result.to_display_dict())
        self.summary_table.setRowCount(len(info))
        for row, (key, value) in enumerate(info.items()):
            self.summary_table.setItem(row, 0, QTableWidgetItem(str(key)))
            self.summary_table.setItem(row, 1, QTableWidgetItem(str(value)))
        self.summary_table.resizeColumnsToContents()

    def _plot_result(self, result: PreprocessingResult) -> None:
        if result.touchstone_s21_result is not None:
            self._plot_touchstone_result(result)
            return

        self.figure.clear()

        freqs_ghz = result.original_dataset.frequencies / 1e9
        original = result.original_dataset.s_parameters
        processed = result.processed_dataset.s_parameters

        orig_flat = original.reshape(original.shape[0], -1)
        proc_flat = processed.reshape(processed.shape[0], -1)
        trace_idx = 0

        ax1 = self.figure.add_subplot(2, 2, 1)
        ax1.plot(freqs_ghz, orig_flat[:, trace_idx].real, label="Real")
        ax1.plot(freqs_ghz, orig_flat[:, trace_idx].imag, label="Imag", alpha=0.8)
        ax1.set_title("Original S — Real / Imag", fontsize=10, pad=8)
        ax1.set_xlabel("Frequency (GHz)", fontsize=8)
        ax1.set_ylabel("Amplitude", fontsize=8)
        ax1.tick_params(labelsize=7)
        ax1.legend(fontsize=7, loc="best", framealpha=0.9)
        ax1.grid(True, alpha=0.3)

        ax2 = self.figure.add_subplot(2, 2, 2)
        ax2.plot(freqs_ghz, proc_flat[:, trace_idx].real, label="Real")
        ax2.plot(freqs_ghz, proc_flat[:, trace_idx].imag, label="Imag", alpha=0.8)
        ax2.set_title("After preprocessing — Real / Imag", fontsize=10, pad=8)
        ax2.set_xlabel("Frequency (GHz)", fontsize=8)
        ax2.set_ylabel("Amplitude", fontsize=8)
        ax2.tick_params(labelsize=7)
        ax2.legend(fontsize=7, loc="best", framealpha=0.9)
        ax2.grid(True, alpha=0.3)

        ax3 = self.figure.add_subplot(2, 2, 3)
        ax3.plot(
            freqs_ghz,
            20 * np.log10(np.abs(orig_flat[:, trace_idx]) + 1e-12),
            label="Original |S|",
            alpha=0.7,
        )
        ax3.plot(
            freqs_ghz,
            20 * np.log10(np.abs(proc_flat[:, trace_idx]) + 1e-12),
            label="Processed |S|",
            alpha=0.7,
        )
        ax3.set_title("Magnitude comparison (dB)", fontsize=10, pad=8)
        ax3.set_xlabel("Frequency (GHz)", fontsize=8)
        ax3.set_ylabel("Magnitude (dB)", fontsize=8)
        ax3.tick_params(labelsize=7)
        ax3.legend(fontsize=7, loc="best", framealpha=0.9)
        ax3.grid(True, alpha=0.3)

        ax4 = self.figure.add_subplot(2, 2, 4)
        mean_mag_before = np.mean(np.abs(orig_flat), axis=1)
        mean_mag_after = np.mean(np.abs(proc_flat), axis=1)
        ax4.plot(freqs_ghz, mean_mag_before, label="Before", alpha=0.7)
        ax4.plot(freqs_ghz, mean_mag_after, label="After", alpha=0.7)
        ax4.set_title("Mean |S| over traces", fontsize=10, pad=8)
        ax4.set_xlabel("Frequency (GHz)", fontsize=8)
        ax4.set_ylabel("Magnitude (linear)", fontsize=8)
        ax4.tick_params(labelsize=7)
        ax4.legend(fontsize=7, loc="best", framealpha=0.9)
        ax4.grid(True, alpha=0.3)

        finish_figure(self.figure)
        self.canvas.draw()

    def _plot_touchstone_result(self, result: PreprocessingResult) -> None:
        self.figure.clear()

        touchstone = result.touchstone_s21_result
        uniform_freqs_ghz = touchstone.uniform_frequencies_hz / 1e9

        # Brief items 12–13: raw |S21| dB, wrapped phase, real, imag BEFORE preprocess
        ax1 = self.figure.add_subplot(3, 2, 1)
        ax1.plot(uniform_freqs_ghz, touchstone.raw_magnitude_db, color="tab:blue")
        ax1.set_title("Before — |S21| (dB)")
        ax1.set_xlabel("Frequency (GHz)")
        ax1.set_ylabel("Magnitude (dB)")
        ax1.grid(True, alpha=0.3)

        ax2 = self.figure.add_subplot(3, 2, 2)
        ax2.plot(uniform_freqs_ghz, touchstone.wrapped_phase_deg, color="tab:purple")
        ax2.set_title("Before — Wrapped Phase")
        ax2.set_xlabel("Frequency (GHz)")
        ax2.set_ylabel("Phase (deg)")
        ax2.grid(True, alpha=0.3)

        ax3 = self.figure.add_subplot(3, 2, 3)
        ax3.plot(uniform_freqs_ghz, touchstone.uniform_s21.real, color="tab:green")
        ax3.set_title("Before — Real(S21)")
        ax3.set_xlabel("Frequency (GHz)")
        ax3.set_ylabel("Real(S21)")
        ax3.grid(True, alpha=0.3)

        ax4 = self.figure.add_subplot(3, 2, 4)
        ax4.plot(uniform_freqs_ghz, touchstone.uniform_s21.imag, color="tab:red")
        ax4.set_title("Before — Imag(S21)")
        ax4.set_xlabel("Frequency (GHz)")
        ax4.set_ylabel("Imag(S21)")
        ax4.grid(True, alpha=0.3)

        ax5 = self.figure.add_subplot(3, 2, 5)
        ax5.plot(
            uniform_freqs_ghz, touchstone.wrapped_phase_deg, label="Wrapped", alpha=0.8
        )
        ax5.plot(
            uniform_freqs_ghz, touchstone.unwrapped_phase_deg, label="Unwrapped", alpha=0.8
        )
        ax5.set_title("Phase Unwrap")
        ax5.set_xlabel("Frequency (GHz)")
        ax5.set_ylabel("Phase (deg)")
        ax5.legend(fontsize=8)
        ax5.grid(True, alpha=0.3)

        ax6 = self.figure.add_subplot(3, 2, 6)
        week3 = result.week3_result
        if week3 is not None and week3.time_s.size:
            t_ns = week3.time_s * 1e9
            ax6.plot(
                t_ns,
                np.abs(week3.time_hamming[:, 0]),
                label="|time Hamming|",
                alpha=0.8,
            )
            if week3.time_reference_subtracted is not None:
                ax6.plot(
                    t_ns,
                    np.abs(week3.time_reference_subtracted[:, 0]),
                    label="|time ref−|",
                    alpha=0.8,
                )
            ax6.set_title("Week 3 — Time Domain")
            ax6.set_xlabel("Time (ns)")
            ax6.set_ylabel("|s(t)|")
        else:
            ax6.plot(
                uniform_freqs_ghz,
                20 * np.log10(np.abs(touchstone.corrected_s21) + 1e-12),
                label="Corrected",
                alpha=0.75,
            )
            ax6.plot(
                uniform_freqs_ghz,
                20 * np.log10(np.abs(touchstone.filtered_s21) + 1e-12),
                label="Filtered",
                alpha=0.75,
            )
            ax6.plot(
                uniform_freqs_ghz,
                20 * np.log10(np.abs(touchstone.windowed_s21) + 1e-12),
                label="Hamming",
                alpha=0.75,
            )
            ax6.set_title("After — Processed Variants")
            ax6.set_xlabel("Frequency (GHz)")
            ax6.set_ylabel("Magnitude (dB)")
        ax6.legend(fontsize=8)
        ax6.grid(True, alpha=0.3)

        finish_figure(self.figure)
        self.canvas.draw()

    def _load_stage_list(self, result: PreprocessingResult) -> None:
        self.stage_list.blockSignals(True)
        self.stage_list.clear()
        for name in (result.stage_outputs or {}):
            self.stage_list.addItem(name)
        self.stage_list.addItem("Freq → time look")
        if self.stage_list.count():
            self.stage_list.setCurrentRow(0)
        self.stage_list.blockSignals(False)
        self._on_stage_selected(self.stage_list.currentItem().text() if self.stage_list.currentItem() else "")

    def _on_module2_step_selected(self, row: int) -> None:
        if row < 0:
            return
        if self.step_list.currentRow() != row:
            self.step_list.blockSignals(True)
            self.step_list.setCurrentRow(row)
            self.step_list.blockSignals(False)
        plot_module2_step(self.steps_figure, row, self.last_result)
        self.steps_canvas.draw()

    def _on_stage_selected(self, name: str) -> None:
        result = self.last_result
        if result is None or not name:
            return
        if name == "Freq → time look":
            dataset = result.processed_dataset
            try:
                time_signals = frequency_to_time(dataset.s_parameters, dataset.frequencies)
                time_s = time_axis_seconds(dataset.frequencies, time_signals.shape[0])
            except Exception as exc:
                show_message(self.stages_figure, f"Freq → time not available: {exc}")
                self.stages_canvas.draw()
                return
            plot_freq_to_time(
                self.stages_figure,
                dataset.frequencies,
                dataset.s_parameters,
                time_s,
                time_signals,
            )
            self.stages_canvas.draw()
            return
        arr = (result.stage_outputs or {}).get(name)
        if arr is None:
            show_message(self.stages_figure, f"No matrix stored for {name}.")
            self.stages_canvas.draw()
            return
        freqs = result.original_dataset.frequencies
        previous = None
        names = list(result.stage_outputs.keys())
        if name in names:
            idx = names.index(name)
            if idx > 0:
                previous = result.stage_outputs.get(names[idx - 1])
        plot_complex_matrix(self.stages_figure, freqs, arr, name, previous=previous)
        self.stages_canvas.draw()


class MainWindow(QMainWindow):
    """
    Purpose:
        Application entry-point window combining Module 1 (UploadPage)
        and Module 2 (PreprocessingPanel) as tabs.
    """

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Microwave Imaging Framework")
        self.resize(1200, 900)

        self.upload_page = UploadPage()
        self.preprocessing_panel = PreprocessingPanel()
        self.reconstruction_panel = ReconstructionPanel()
        self._session_dataset: MicrowaveDataset | None = None
        self._auto_continue_to_reconstruction = False

        tabs = QTabWidget()
        tabs.addTab(self._page_scroll(self.upload_page), "Acquisition")
        tabs.addTab(self._page_scroll(self.preprocessing_panel), "Preprocessing")
        tabs.addTab(self._page_scroll(self.reconstruction_panel), "Reconstruction")
        self.setCentralWidget(tabs)

        toolbar = QToolBar("Session")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)
        self.report_action = toolbar.addAction("Download Final Report")
        self.report_action.setToolTip(
            "Copy the latest auto-saved report (and figures) to a folder you choose"
        )
        self.report_action.triggered.connect(self._download_final_report)
        self.demo_action = toolbar.addAction("Demo: A3F2")
        self.demo_action.setToolTip(
            "Load gen3 phantom A3F2 (3 cm tumour), apply the gen3 layout, and show region #1 on the label."
        )
        self.demo_action.triggered.connect(self._run_a3f2_demo)
        self.auto_report_label = QLabel("Auto-report: waiting for pipeline…")
        self.auto_report_label.setObjectName("hintLabel")
        toolbar.addWidget(self.auto_report_label)

        self.upload_page.dataset_loaded.connect(self._on_dataset_loaded)
        self.upload_page.auto_validation_finished.connect(self._on_auto_validation_finished)
        self.preprocessing_panel.preprocessing_completed.connect(
            self._on_preprocessing_completed
        )
        self.reconstruction_panel.export_report_button.clicked.connect(
            self._download_final_report
        )
        self.reconstruction_panel.reconstruction_completed.connect(
            self._on_reconstruction_completed
        )
        self._tabs = tabs
        self._results_dir = str(
            (Path(__file__).resolve().parent.parent / "results")
        )
        self._latest_report_paths: dict[str, str] = {}

    def _page_scroll(self, page: QWidget) -> QScrollArea:
        """Let a full module page scroll when the window is shorter than its content."""
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QScrollArea.Shape.NoFrame)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        area.setWidget(page)
        return area

    def _run_a3f2_demo(self) -> None:
        """One click: the labelled gen3 scan, the gen3 layout, and region #1 on the tumour."""
        fd_path = (
            Path(__file__).resolve().parent.parent.parent
            / "umbmid"
            / "simple-clean"
            / "matlab-data3"
            / "fd_data_gen_three_s11.mat"
        )
        if not fd_path.is_file():
            QMessageBox.warning(
                self,
                "Demo file missing",
                f"Could not find the gen3 cube:\n{fd_path}",
            )
            return
        from data_loader.bmid_loader import list_bmid_scans

        scan_index = None
        for scan in list_bmid_scans(str(fd_path)):
            if (
                scan.phant_id == "A3F2"
                and scan.has_tumor
                and scan.tum_diam_cm is not None
                and abs(float(scan.tum_diam_cm) - 3.0) < 1e-6
            ):
                scan_index = int(scan.index)
                break
        if scan_index is None:
            QMessageBox.warning(self, "Demo scan missing", "A3F2 with a 3 cm tumour was not in the gen3 cube.")
            return

        self.demo_action.setEnabled(False)
        self.auto_report_label.setText("Demo: loading A3F2…")
        QApplication.processEvents()
        self.upload_page.load_dataset_from_path(str(fd_path), scan_index=scan_index)
        panel = self.reconstruction_panel
        panel.radius_combo.setCurrentText("18 cm")
        panel.speed_combo.setCurrentText("2.1e8 m/s")
        panel.span_combo.setCurrentText("12 cm x 12 cm")
        panel.rotation_combo.setCurrentText("CW")
        panel.angle_offset_combo.setCurrentText("170° (gen3)")
        panel.phase_delay_combo.setCurrentText("On (BMID)")
        panel.arc_combo.setCurrentText("355° (BMID)")
        panel.clutter_combo.setCurrentText("Rotational mean")
        panel.grid_combo.setCurrentText("64x64")
        self._tabs.setCurrentIndex(2)
        self.auto_report_label.setText("Demo: reconstructing…")
        QApplication.processEvents()
        panel.on_run_clicked()
        for index in range(panel.content_tabs.count()):
            if panel.content_tabs.tabText(index) == "Compare":
                panel.content_tabs.setCurrentIndex(index)
                break
        self.auto_report_label.setText("Demo: A3F2 ready. Region #1 is the tumour.")
        self.demo_action.setEnabled(True)

    def _on_dataset_loaded(self, dataset: MicrowaveDataset) -> None:
        self._session_dataset = dataset
        self.preprocessing_panel.set_dataset(dataset)
        self.reconstruction_panel.set_dataset(dataset)
        self.reconstruction_panel.last_snapshot = None
        self.reconstruction_panel.export_report_button.setEnabled(False)
        self._tabs.setCurrentWidget(self.preprocessing_panel)
        self.auto_report_label.setText(
            "Auto-report: dataset loaded — run preprocess/reconstruct"
        )
        if self._auto_continue_to_reconstruction:
            self.preprocessing_panel.on_run_clicked()

    def _on_preprocessing_completed(self, result: PreprocessingResult) -> None:
        self.reconstruction_panel.set_processed_dataset(result.processed_dataset)
        self._tabs.setCurrentWidget(self.reconstruction_panel)
        self._autosave_session_report(reason="preprocessing")
        if self._auto_continue_to_reconstruction:
            self._auto_continue_to_reconstruction = False
            self.reconstruction_panel.on_run_clicked()

    def _on_auto_validation_finished(self, batch) -> None:
        showcase = pick_showcase_result(batch)
        if showcase is None:
            return
        self._auto_continue_to_reconstruction = True
        self.auto_report_label.setText(
            "Auto-report: loading showcase tumor case into GUI…"
        )
        self.upload_page.load_dataset_from_path(
            showcase.target.measurement_path,
            scan_index=showcase.target.scan_index,
        )

    def _on_reconstruction_completed(self, _snapshot) -> None:
        self.reconstruction_panel.export_report_button.setEnabled(True)
        self._autosave_session_report(reason="reconstruction")

    def _build_report_context(self) -> SessionReportContext | None:
        dataset = self._session_dataset or self.reconstruction_panel.dataset
        preprocessing = self.preprocessing_panel.last_result
        reconstruction = self.reconstruction_panel.last_snapshot
        if dataset is None and preprocessing is None and reconstruction is None:
            return None
        return SessionReportContext(
            dataset=dataset,
            preprocessing=preprocessing,
            reconstruction=reconstruction,
        )

    def _autosave_session_report(self, reason: str) -> None:
        """Rewrite results/latest_session_report.* in place (no timestamped copies)."""
        ctx = self._build_report_context()
        if ctx is None:
            return

        try:
            os.makedirs(self._results_dir, exist_ok=True)
            figure_paths: list[str] = []
            if ctx.reconstruction is not None:
                figure_paths = self.reconstruction_panel.save_figures(
                    self._results_dir, "latest_session_report"
                )

            latest_paths = write_session_report(
                ctx,
                output_dir=self._results_dir,
                basename="latest_session_report",
                figure_paths=figure_paths,
            )
            self._latest_report_paths = latest_paths
            self.auto_report_label.setText(
                f"Auto-report updated ({reason}): results/latest_session_report.md"
            )
            logger.info(
                "Auto-saved session report (%s) to %s",
                reason,
                latest_paths["markdown"],
            )
        except Exception:
            logger.exception("Auto-save of session report failed")
            self.auto_report_label.setText("Auto-report: save failed (see log)")

    def _download_final_report(self) -> None:
        ctx = self._build_report_context()
        if ctx is None:
            QMessageBox.information(
                self,
                "Nothing to Export",
                "Load a dataset (and optionally run preprocessing / reconstruction) before downloading a report.",
            )
            return

        # Always generate into the project results/ folder first (reliable on Windows),
        # then optionally copy the artifacts to a user-chosen folder.
        self._autosave_session_report(reason="manual-export")

        results_dir = Path(self._results_dir).expanduser().resolve()
        results_dir.mkdir(parents=True, exist_ok=True)

        try:
            paths = self._latest_report_paths or {}
            generated = []
            for key in ("markdown", "json"):
                if paths.get(key):
                    generated.append(paths[key])
            for extra in results_dir.glob("latest_session_report*.png"):
                extra_s = str(extra)
                if extra_s not in generated:
                    generated.append(extra_s)
            figure_paths = [p for p in generated if p.lower().endswith(".png")]

            target_dir = QFileDialog.getExistingDirectory(
                self,
                "Optional: choose a folder to copy the report (Cancel keeps it in results/)",
                str(results_dir),
            )

            copied: list[str] = []
            copy_note = ""
            if target_dir:
                dest_root = Path(target_dir).expanduser().resolve()
                try:
                    dest_root.mkdir(parents=True, exist_ok=True)
                    for src in generated:
                        src_path = Path(src)
                        if not src_path.is_file():
                            continue
                        dest = dest_root / src_path.name
                        shutil.copy2(src_path, dest)
                        copied.append(str(dest))
                    copy_note = f"\n\nCopied to:\n{dest_root}"
                except OSError as copy_exc:
                    logger.exception("Copy to chosen folder failed")
                    copy_note = (
                        f"\n\nCould not copy to:\n{dest_root}\n"
                        f"Reason: {copy_exc}\n"
                        "Report is still available under results/."
                    )

            md_path = paths.get("markdown") or str(results_dir / "latest_session_report.md")
            json_path = paths.get("json") or str(results_dir / "latest_session_report.json")
            message = (
                f"Report saved under results/:\n\n"
                f"Markdown: {md_path}\n"
                f"JSON: {json_path}"
                f"{copy_note}"
            )
            if copied:
                message += "\nFiles:\n- " + "\n- ".join(Path(p).name for p in copied)
            elif figure_paths:
                message += "\nFigures:\n- " + "\n- ".join(Path(p).name for p in figure_paths)
            QMessageBox.information(self, "Final Report Saved", message)
            logger.info("Session report written to %s", md_path)
        except Exception as exc:
            logger.exception("Failed to write session report")
            QMessageBox.critical(
                self,
                "Report Export Failed",
                f"{exc}\n\nTip: reports are written to:\n{results_dir}",
            )
