from pathlib import Path

import numpy as np
from ase.io import write
from ase.geometry import find_mic

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QFileDialog, QMessageBox, QFrame, QListWidget, QSplitter, QComboBox,
    QStackedWidget, QSpinBox, QSlider, QTableWidget, QTableWidgetItem,
    QHeaderView, QGroupBox, QDoubleSpinBox, QLineEdit, QTextBrowser
)


from core.project import HighRespectProject
from core.structures import load_structure, get_structure_information
from core.atom_matching import match_atoms
from interpolation.interpolation_manager import interpolate_structures, get_available_methods
from core.mace_calculations import copy_interpolation_image, relax_structure, run_climbing_image_neb
from visualization.structure_viewer import StructureViewer
from gui.calculation_panel import CalculationPanel
from gui.xas_analysis_panel import XASAnalysisPanel


class CalculationWorker(QThread):
    """Run a computational backend function without blocking the Qt GUI."""
    result_ready = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, function, kwargs, parent=None):
        super().__init__(parent)
        self.function = function
        self.kwargs = kwargs

    def run(self):
        try:
            self.result_ready.emit(self.function(**self.kwargs))
        except Exception as exc:
            self.error.emit(str(exc))


class MainWindow(QMainWindow):
    """Main HEKATE window with project, structures and pathway pages."""

    def __init__(self):
        super().__init__()
        self.project = None
        self.atoms = {}
        self.atom_mapping = None
        self.interpolation_images = []
        self.interpolation_export_format = "extxyz"
        self.calculation_worker = None
        self._calculation_mode = None
        self._mace_relaxation_context = None
        self.setWindowTitle("HEKATE")
        self.resize(1450, 950)
        self.setup_ui()

    # ------------------------------------------------------------------
    # Interface construction
    # ------------------------------------------------------------------
    def setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(220)
        sidebar_layout = QVBoxLayout(sidebar)
        logo = QLabel("HEKATE")
        logo.setObjectName("title")
        version = QLabel("Version 1.0")
        version.setObjectName("subtitle")
        sidebar_layout.addWidget(logo)
        sidebar_layout.addWidget(version)
        sidebar_layout.addSpacing(25)

        self.navigation = QListWidget()
        self.navigation.addItems([ "Project", "Structures", "Interpolation", "Optimisation", "Calculations", "XAS Analysis", "Info"])
        sidebar_layout.addWidget(self.navigation)
        sidebar_layout.addStretch()

        self.pages = QStackedWidget()
        self.project_page = self._build_project_page()
        self.structures_page = self._build_structures_page()
        self.interpolation_page = self._build_interpolation_page()
        self.pages.addWidget(self.project_page)
        self.pages.addWidget(self.structures_page)
        self.pages.addWidget(self.interpolation_page)
        self.optimisation_page = self._build_optimisation_page()
        self.pages.addWidget(self.optimisation_page)
        self.calculations_page = CalculationPanel(self)
        self.pages.addWidget(self.calculations_page)
        self.xas_analysis_page = XASAnalysisPanel(self)
        self.pages.addWidget(self.xas_analysis_page)
        self.pages.addWidget(self._build_info_page())
        self.navigation.currentRowChanged.connect(self.pages.setCurrentIndex)
        self.navigation.setCurrentRow(0)

        main_layout.addWidget(sidebar)
        main_layout.addWidget(self.pages, 1)
        self.statusBar().showMessage("Ready")
        self.update_viewer_choices()
        self.update_interpolation_controls()

    def _page_shell(self, title, subtitle=None):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(12)
        heading = QHBoxLayout()
        title_label = QLabel(title)
        title_label.setObjectName("title")
        heading.addWidget(title_label)
        heading.addStretch()
        self.project_label = getattr(self, "project_label", None)
        layout.addLayout(heading)
        if subtitle:
            note = QLabel(subtitle)
            note.setWordWrap(True)
            note.setObjectName("subtitle")
            layout.addWidget(note)
        return page, layout

    def _build_project_page(self):
        page, layout = self._page_shell("Project", "Create or open a HEKATE project to begin working with reaction structures.")
        self.project_label = QLabel("No project loaded")
        self.project_label.setStyleSheet("font-size: 15pt; font-weight: bold;")
        layout.addWidget(self.project_label)
        buttons = QHBoxLayout()
        for label, callback in (("New Project", self.new_project), ("Open Project", self.open_project), ("Close Project", self.close_project)):
            button = QPushButton(label)
            button.clicked.connect(callback)
            buttons.addWidget(button)
        buttons.addStretch()
        layout.addLayout(buttons)
        overview = QGroupBox("Getting started")
        overview_layout = QVBoxLayout(overview)
        overview_layout.addWidget(QLabel(
            "1. Create or open a project.\n"
            "2. In Structures, load the initial and final geometries, compare them, "
            "then pair and align corresponding atoms.\n"
            "3. In Interpolation, generate and inspect the intermediate pathway images."
        ))
        layout.addWidget(overview)
        layout.addStretch()
        return page

    def _build_structures_page(self):
        page, layout = self._page_shell(
            "Structures",
            "Load both endpoints, compare their composition and geometry, then determine atom correspondence and align the final structure."
        )
        panels = QSplitter(Qt.Orientation.Horizontal)
        self.initial_panel = self.create_structure_panel("Initial structure", "initial")
        self.final_panel = self.create_structure_panel("Final structure", "final")
        panels.addWidget(self.initial_panel)
        panels.addWidget(self.final_panel)
        layout.addWidget(panels)

        action_row = QHBoxLayout()
        self.compare_button = QPushButton("Compare structures")
        self.compare_button.clicked.connect(lambda checked=False: self.compare_structures(show_dialog=True))
        self.pair_button = QPushButton("Pair atoms and align")
        self.pair_button.clicked.connect(self.pair_and_align_structures)
        action_row.addWidget(self.compare_button)
        action_row.addWidget(self.pair_button)
        action_row.addStretch()
        layout.addLayout(action_row)

        self.comparison_label = QLabel("Load both structures to compare them.")
        self.comparison_label.setWordWrap(True)
        self.comparison_label.setObjectName("panel")
        self.comparison_label.setStyleSheet("padding: 10px;")
        layout.addWidget(self.comparison_label)

        self.mapping_table = QTableWidget(0, 4)
        self.mapping_table.setHorizontalHeaderLabels([
            "Initial atom", "Element", "Matched final atom", "Distance after alignment (Å)"
        ])
        self.mapping_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.mapping_table.setMaximumHeight(190)
        layout.addWidget(QLabel("Atom correspondence"))
        layout.addWidget(self.mapping_table)

        viewer_frame = QFrame()
        viewer_frame.setObjectName("panel")
        viewer_layout = QVBoxLayout(viewer_frame)
        viewer_layout.addWidget(QLabel("3D Structure Viewer"))
        selector_row = QHBoxLayout()
        selector_row.addWidget(QLabel("Display structure:"))
        self.structure_selector = QComboBox()
        self.structure_selector.currentIndexChanged.connect(self.display_selected_structure)
        selector_row.addWidget(self.structure_selector)
        selector_row.addStretch()
        viewer_layout.addLayout(selector_row)
        self.viewer = StructureViewer()
        viewer_layout.addWidget(self.viewer, 1)
        self.atom_information_label = QLabel("No atom selected")
        self.atom_information_label.setWordWrap(True)
        self.atom_information_label.setStyleSheet("padding: 9px; background-color: #202938; border-radius: 6px; color: #DCE3EC;")
        viewer_layout.addWidget(self.atom_information_label)
        self.viewer.atom_selected.connect(self.update_atom_information)
        layout.addWidget(viewer_frame, 2)
        return page

    def _build_interpolation_page(self):
        page, layout = self._page_shell(
            "Interpolation",
            "Choose Cartesian linear, fractional-coordinate or cubic-spline interpolation. The selected method operates on the atom-matched final structure."
        )
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Method:"))
        self.interpolation_method_combo = QComboBox()
        self.interpolation_method_combo.addItem("Cartesian linear", "linear")
        self.interpolation_method_combo.addItem("Fractional coordinates", "fractional")
        self.interpolation_method_combo.addItem("Cubic spline", "spline")
        controls.addWidget(self.interpolation_method_combo)
        controls.addWidget(QLabel("Intermediate images:"))
        self.image_count_spin = QSpinBox()
        self.image_count_spin.setRange(1, 200)
        self.image_count_spin.setValue(5)
        controls.addWidget(self.image_count_spin)
        self.generate_button = QPushButton("Generate interpolation")
        self.generate_button.clicked.connect(self.generate_interpolation)
        controls.addWidget(self.generate_button)
        controls.addStretch()
        layout.addLayout(controls)

        self.interpolation_method_help = QLabel(
            "Linear: straight Cartesian path. Fractional: interpolate fractional coordinates (requires a nonsingular common cell). "
            "Spline: smooth natural cubic spline between endpoints."
        )
        self.interpolation_method_help.setWordWrap(True)
        self.interpolation_method_help.setObjectName("subtitle")
        layout.addWidget(self.interpolation_method_help)
        self.interpolation_status = QLabel("No interpolation generated yet.")
        self.interpolation_status.setWordWrap(True)
        layout.addWidget(self.interpolation_status)

        browse = QHBoxLayout()
        browse.addWidget(QLabel("Current image:"))
        self.image_selector = QComboBox()
        self.image_selector.currentIndexChanged.connect(self.select_interpolation_image)
        browse.addWidget(self.image_selector)
        self.image_slider = QSlider(Qt.Orientation.Horizontal)
        self.image_slider.setRange(0, 0)
        self.image_slider.valueChanged.connect(self.select_interpolation_slider)
        browse.addWidget(self.image_slider, 1)
        self.image_counter = QLabel("0 / 0")
        browse.addWidget(self.image_counter)
        layout.addLayout(browse)

        viewer_frame = QFrame()
        viewer_frame.setObjectName("panel")
        viewer_layout = QVBoxLayout(viewer_frame)
        viewer_layout.addWidget(QLabel("Intermediate Structure Viewer"))
        self.interpolation_viewer = StructureViewer()
        viewer_layout.addWidget(self.interpolation_viewer, 1)
        self.interpolation_atom_info = QLabel("Generate an interpolation to view its images.")
        self.interpolation_atom_info.setWordWrap(True)
        viewer_layout.addWidget(self.interpolation_atom_info)
        self.interpolation_viewer.atom_selected.connect(self.update_interpolation_atom_information)
        layout.addWidget(viewer_frame, 1)

        export_row = QHBoxLayout()
        self.export_selected_button = QPushButton("Export current image")
        self.export_selected_button.clicked.connect(self.export_current_image)
        self.export_all_button = QPushButton("Export all images")
        self.export_all_button.clicked.connect(self.export_all_images)
        export_row.addWidget(self.export_selected_button)
        export_row.addWidget(self.export_all_button)
        export_row.addStretch()
        layout.addLayout(export_row)
        return page

    def _build_optimisation_page(self):
        page, layout = self._page_shell(
            "MACE Optimisation & Transition-State Search",
            "Optional local calculations using a trained MACE foundation/model potential. Install mace-torch and PyTorch separately; calculations run in a worker thread."
        )
        model_group = QGroupBox("MACE model")
        model_layout = QVBoxLayout(model_group)
        model_row = QHBoxLayout()
        self.mace_model_path = QLineEdit()
        self.mace_model_path.setPlaceholderText("Select a compatible MACE .model / checkpoint file")
        model_row.addWidget(self.mace_model_path, 1)
        browse_model = QPushButton("Browse…")
        browse_model.clicked.connect(self.browse_mace_model)
        model_row.addWidget(browse_model)
        model_layout.addLayout(model_row)
        options = QHBoxLayout()
        options.addWidget(QLabel("Device:"))
        self.mace_device_combo = QComboBox()
        self.mace_device_combo.addItems(["cpu", "cuda"])
        options.addWidget(self.mace_device_combo)
        options.addWidget(QLabel("Precision:"))
        self.mace_dtype_combo = QComboBox()
        self.mace_dtype_combo.addItems(["float64", "float32"])
        options.addWidget(self.mace_dtype_combo)
        options.addWidget(QLabel("fmax (eV/Å):"))
        self.mace_fmax_spin = QDoubleSpinBox()
        self.mace_fmax_spin.setRange(0.001, 1.0)
        self.mace_fmax_spin.setDecimals(3)
        self.mace_fmax_spin.setSingleStep(0.01)
        self.mace_fmax_spin.setValue(0.05)
        options.addWidget(self.mace_fmax_spin)
        options.addWidget(QLabel("Max steps:"))
        self.mace_steps_spin = QSpinBox()
        self.mace_steps_spin.setRange(1, 10000)
        self.mace_steps_spin.setValue(500)
        options.addWidget(self.mace_steps_spin)
        model_layout.addLayout(options)
        layout.addWidget(model_group)

        relax_group = QGroupBox("Structure relaxation")
        relax_layout = QVBoxLayout(relax_group)
        relax_row = QHBoxLayout()
        relax_row.addWidget(QLabel("Structure to relax:"))
        self.relax_target_combo = QComboBox()
        self.relax_target_combo.addItem("Initial structure", "initial")
        self.relax_target_combo.addItem("Final structure", "final")
        self.relax_target_combo.addItem("Current interpolation image", "current")
        relax_row.addWidget(self.relax_target_combo)
        relax_row.addWidget(QLabel("Optimizer:"))
        self.mace_optimizer_combo = QComboBox()
        self.mace_optimizer_combo.addItems(["BFGS", "FIRE"])
        relax_row.addWidget(self.mace_optimizer_combo)
        self.relax_button = QPushButton("Relax structure with MACE")
        self.relax_button.clicked.connect(self.start_mace_relaxation)
        relax_row.addWidget(self.relax_button)
        relax_layout.addLayout(relax_row)
        layout.addWidget(relax_group)

        neb_group = QGroupBox("Transition-state / pathway search")
        neb_layout = QVBoxLayout(neb_group)
        neb_note = QLabel(
            "Climbing-image NEB (CI-NEB) optimises the generated pathway with fixed endpoints. "
            "The highest-energy image is reported as a transition-state candidate, not automatically as a verified first-order saddle point. "
            "Generate at least one intermediate image first."
        )
        neb_note.setWordWrap(True)
        neb_layout.addWidget(neb_note)
        neb_row = QHBoxLayout()
        neb_row.addWidget(QLabel("Spring constant (eV/Å²):"))
        self.neb_spring_spin = QDoubleSpinBox()
        self.neb_spring_spin.setRange(0.001, 10.0)
        self.neb_spring_spin.setDecimals(3)
        self.neb_spring_spin.setValue(0.1)
        neb_row.addWidget(self.neb_spring_spin)
        neb_row.addWidget(QLabel("Initial interpolation:"))
        self.neb_interpolation_combo = QComboBox()
        self.neb_interpolation_combo.addItems(["idpp", "linear"])
        neb_row.addWidget(self.neb_interpolation_combo)
        self.neb_button = QPushButton("Run MACE climbing-image NEB")
        self.neb_button.clicked.connect(self.start_mace_neb)
        neb_row.addWidget(self.neb_button)
        neb_layout.addLayout(neb_row)
        layout.addWidget(neb_group)

        self.mace_status = QLabel("No MACE calculation has been run.")
        self.mace_status.setWordWrap(True)
        self.mace_status.setObjectName("panel")
        self.mace_status.setStyleSheet("padding: 10px;")
        layout.addWidget(self.mace_status)
        layout.addStretch()
        return page

    # ------------------------------------------------------------------
    # Optional MACE calculation workflows
    # ------------------------------------------------------------------
    def browse_mace_model(self):
        filename, _ = QFileDialog.getOpenFileName(
            self, "Select MACE model", "", "MACE model files (*.model *.pt *.pth *.torch);;All files (*)"
        )
        if filename:
            self.mace_model_path.setText(filename)

    def _mace_common_options(self):
        if self.project is None:
            raise ValueError("Create or open a project before running calculations.")
        model = self.mace_model_path.text().strip()
        if not model:
            raise ValueError("Select a MACE model file first.")
        return {
            "model_path": model,
            "device": self.mace_device_combo.currentText(),
            "dtype": self.mace_dtype_combo.currentText(),
            "fmax": self.mace_fmax_spin.value(),
            "steps": self.mace_steps_spin.value(),
        }

    def _start_calculation(self, mode, function, kwargs):
        if self.calculation_worker is not None and self.calculation_worker.isRunning():
            QMessageBox.information(self, "Calculation running", "Please wait for the current MACE calculation to finish.")
            return
        self._calculation_mode = mode
        for widget in (self.relax_button, self.neb_button):
            widget.setEnabled(False)
        self.mace_status.setText("MACE calculation running in the background…")
        self.statusBar().showMessage("MACE calculation running…")
        self.calculation_worker = CalculationWorker(function, kwargs, self)
        self.calculation_worker.result_ready.connect(self._on_mace_result)
        self.calculation_worker.error.connect(self._on_mace_error)
        self.calculation_worker.finished.connect(self._on_mace_worker_finished)
        self.calculation_worker.start()

    def start_mace_relaxation(self):
        try:
            options = self._mace_common_options()
            target = self.relax_target_combo.currentData()

            self._mace_relaxation_context = {"target": target}
            if target == "current":
                if not self.interpolation_images:
                    raise ValueError(
                        "Generate an interpolation before relaxing its current image."
                    )

                # The selector's item data is the canonical pathway index. The
                # slider is kept in sync for display; reject any stale mismatch
                # instead of silently relaxing a different image.
                selected_index = self.image_selector.currentData()
                if selected_index is None:
                    selected_index = self.image_slider.value()
                selected_index = int(selected_index)
                slider_index = int(self.image_slider.value())
                if selected_index != slider_index:
                    raise RuntimeError(
                        "The interpolation selector and slider are out of sync. "
                        "Select the desired image again before starting relaxation."
                    )
                atoms = copy_interpolation_image(self.interpolation_images, selected_index)
                self._mace_relaxation_context = {
                    "target": "interpolation_image",
                    "image_index": selected_index,
                    "image_number": selected_index + 1,
                    "image_label": self.image_selector.currentText(),
                    "input_formula": atoms.get_chemical_formula(),
                    "input_atom_count": len(atoms),
                }

                # Use the initial structure's format for interpolated images.
                self._calculation_input_file = str(
                    self.project.get_structure_path("initial")
                )

            else:
                if target not in self.atoms:
                    raise ValueError(f"Load the {target} structure first.")

                atoms = self.atoms[target].copy()
                self._mace_relaxation_context.update({
                    "input_formula": atoms.get_chemical_formula(),
                    "input_atom_count": len(atoms),
                })

                # Get the actual original input file path.
                self._calculation_input_file = str(
                    self.project.get_structure_path(target)
                )

            options.update({
                "atoms": atoms,
                "optimizer": self.mace_optimizer_combo.currentText()
            })

            self._start_calculation(
                "relax",
                relax_structure,
                options
            )
            if target == "current":
                self.mace_status.setText(
                    f"MACE is relaxing interpolation image {self._mace_relaxation_context['image_number']} "
                    f"(index {self._mace_relaxation_context['image_index']}; "
                    f"{self._mace_relaxation_context['image_label']}). "
                    "The selected image was copied as the calculation input; the pathway itself remains unchanged."
                )

        except Exception as error:
            QMessageBox.warning(self, "Cannot start relaxation", str(error))

    def start_mace_neb(self):
        try:
            options = self._mace_common_options()
            if len(self.interpolation_images) < 3:
                raise ValueError("Generate an interpolation with at least one intermediate image first.")
            options.update({
                "images": [image.copy() for image in self.interpolation_images],
                "spring": self.neb_spring_spin.value(),
                "interpolation": self.neb_interpolation_combo.currentText(),
            })
            self._start_calculation("neb", run_climbing_image_neb, options)
        except Exception as error:
            QMessageBox.warning(self, "Cannot start CI-NEB", str(error))

    def _calculation_output_dir(self):
        from datetime import datetime
        folder = self.project.project_dir / "calculations" / ("mace_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
        folder.mkdir(parents=True, exist_ok=True)
        return folder


    def _on_mace_result(self, result):
        try:
            from ase.io import write as ase_write
            from pathlib import Path
            import json

            output_dir = self._calculation_output_dir()

            if self._calculation_mode == "relax":
                atoms = result["atoms"]

                # Determine the output format from the original input file.
                # Set self._calculation_input_file when starting the calculation.
                input_file = getattr(self, "_calculation_input_file", None)

                supported_formats = {
                    ".cif": ("cif", ".cif"),
                    ".xyz": ("xyz", ".xyz"),
                    ".extxyz": ("extxyz", ".extxyz"),
                }

                input_suffix = (
                    Path(input_file).suffix.lower()
                    if input_file else ".extxyz"
                )

                output_format, output_extension = supported_formats.get(
                    input_suffix, ("extxyz", ".extxyz")
                )

                relaxation_context = getattr(self, "_mace_relaxation_context", {}) or {}
                if relaxation_context.get("target") == "interpolation_image":
                    output_stem = f"relaxed_interpolation_image_{relaxation_context['image_number']:03d}"
                else:
                    output_stem = f"relaxed_{relaxation_context.get('target', 'structure')}_structure"
                output_file = output_dir / f"{output_stem}{output_extension}"

                ase_write(
                    str(output_file),
                    atoms,
                    format=output_format
                )

                report = {
                    key: result[key]
                    for key in (
                        "initial_energy",
                        "final_energy",
                        "max_force",
                        "converged",
                        "steps",
                    )
                }

                report["structure_file"] = str(output_file)
                report["output_format"] = output_format
                report["relaxation_source"] = relaxation_context

                if relaxation_context.get("target") == "interpolation_image":
                    selected_description = (
                        f"Selected interpolation image {relaxation_context['image_number']} "
                        f"(index {relaxation_context['image_index']}; {relaxation_context['image_label']})"
                    )
                else:
                    selected_description = f"Selected structure: {relaxation_context.get('target', 'unknown')}"

                self.mace_status.setText(
                    f"Relaxation finished. {selected_description}. "
                    f"Converged: {result['converged']} | "
                    f"Steps: {result['steps']}\n"
                    f"Energy: {result['initial_energy']:.6f} → "
                    f"{result['final_energy']:.6f} eV | "
                    f"Maximum force: {result['max_force']:.4f} eV/Å\n"
                    f"Saved: {output_file}\n"
                    "The original interpolation pathway has not been modified."
                )

                self.interpolation_viewer.set_structure(atoms)
                if relaxation_context.get("target") == "interpolation_image":
                    self.interpolation_atom_info.setText(
                        f"Relaxed result from interpolation image {relaxation_context['image_number']} "
                        f"(index {relaxation_context['image_index']}). Original pathway image retained unchanged."
                    )

            else:
                images = result["images"]

                path_file = output_dir / "ci_neb_pathway.extxyz"
                ase_write(str(path_file), images, format="extxyz")

                ts_file = output_dir / "transition_state_candidate.extxyz"
                ase_write(
                    str(ts_file),
                    result["ts_candidate"],
                    format="extxyz"
                )

                report = {
                    key: result[key]
                    for key in (
                        "energies",
                        "ts_index",
                        "barrier_forward",
                        "barrier_reverse",
                        "converged",
                        "steps",
                    )
                }

                report["pathway_file"] = str(path_file)
                report["ts_candidate_file"] = str(ts_file)

                self.interpolation_images = images
                self._refresh_interpolation_browser()
                self.display_interpolation_image(result["ts_index"])

                self.mace_status.setText(
                    f"CI-NEB finished. Converged: {result['converged']} | "
                    f"Steps: {result['steps']}\n"
                    f"TS candidate: image {result['ts_index'] + 1} | "
                    f"Forward barrier: {result['barrier_forward']:.4f} eV | "
                    f"Reverse barrier: {result['barrier_reverse']:.4f} eV\n"
                    f"Saved pathway: {path_file}\n"
                    f"TS candidate: {ts_file}"
                )

            with open(
                output_dir / "summary.json",
                "w",
                encoding="utf-8"
            ) as stream:
                json.dump(report, stream, indent=2)

            self.statusBar().showMessage(
                f"MACE results saved to {output_dir}"
            )

        except Exception as error:
            self._on_mace_error(str(error))
    

    def _refresh_interpolation_browser(self):
        self.image_selector.blockSignals(True)
        self.image_selector.clear()
        for i in range(len(self.interpolation_images)):
            if i == 0:
                label = "Initial (0%)"
            elif i == len(self.interpolation_images) - 1:
                label = "Final (100%)"
            else:
                label = f"Image {i}"
            self.image_selector.addItem(label, i)
        self.image_selector.blockSignals(False)
        self.image_slider.blockSignals(True)
        self.image_slider.setRange(0, max(0, len(self.interpolation_images) - 1))
        self.image_slider.setValue(0)
        self.image_slider.blockSignals(False)
        self.update_interpolation_controls()

    def _on_mace_error(self, message):
        self.mace_status.setText(f"MACE calculation failed: {message}")
        self.statusBar().showMessage("MACE calculation failed")
        QMessageBox.critical(self, "MACE calculation failed", message)

    def _on_mace_worker_finished(self):
        self.relax_button.setEnabled(True)
        self.neb_button.setEnabled(True)
        self.calculation_worker = None

    def _build_placeholder_page(self, name):
        page, layout = self._page_shell(name, f"The {name} workspace is not implemented in this development stage.")
        layout.addStretch()
        return page

    # ------------------------------------------------------------------
    # Structure panels and project operations
    # ------------------------------------------------------------------
    def create_structure_panel(self, title, role):
        panel = QFrame()
        panel.setObjectName("panel")
        layout = QVBoxLayout(panel)
        title_label = QLabel(title)
        title_label.setStyleSheet("font-size: 13pt; font-weight: bold;")
        information = QLabel("No structure loaded")
        information.setWordWrap(True)
        load_button = QPushButton("Load structure")
        load_button.clicked.connect(lambda checked=False, r=role: self.load_structure_file(r))
        layout.addWidget(title_label)
        layout.addWidget(information)
        layout.addStretch()
        layout.addWidget(load_button)
        panel.information_label = information
        return panel

    def new_project(self):
        folder = QFileDialog.getExistingDirectory(self, "Select project directory")
        if not folder:
            return
        project = HighRespectProject(Path(folder))
        if project.config_file.exists():
            QMessageBox.warning(self, "Project already exists", "This directory already contains a HighRespect project.")
            return
        project.create(Path(folder).name)
        self.set_project(project)

    def open_project(self):
        folder = QFileDialog.getExistingDirectory(self, "Select HighRespect project")
        if not folder:
            return
        try:
            project = HighRespectProject(folder)
            project.load()
            self.set_project(project)
        except Exception as error:
            QMessageBox.critical(self, "Project loading error", str(error))

    def close_project(self):
        if self.project is None:
            return
        self.project = None
        self.atoms.clear()
        self.atom_mapping = None
        self.interpolation_images = []
        self.project_label.setText("No project loaded")
        self.initial_panel.information_label.setText("No structure loaded")
        self.final_panel.information_label.setText("No structure loaded")
        self.comparison_label.setText("Load both structures to compare them.")
        self.mapping_table.setRowCount(0)
        self.interpolation_status.setText("No interpolation generated yet.")
        self.viewer.clear()
        self.interpolation_viewer.clear()
        self.update_viewer_choices()
        self.update_interpolation_controls()
        if hasattr(self, "calculations_page"):
            self.calculations_page.refresh_project_sources()
        self.statusBar().showMessage("No project loaded")

    def set_project(self, project):
        self.project = project
        self.project_label.setText(project.data.get("name", "Unnamed project"))
        self.statusBar().showMessage(f"Project loaded: {project.project_dir}")
        self.atoms.clear()
        self.atom_mapping = None
        self.interpolation_images = []
        self.viewer.clear()
        self.interpolation_viewer.clear()
        self.refresh_structures()
        self.update_interpolation_controls()
        if hasattr(self, "calculations_page"):
            self.calculations_page.refresh_project_sources()

    def load_structure_file(self, role):
        if self.project is None:
            QMessageBox.warning(self, "No project", "Please create or open a project first.")
            return
        filename, _ = QFileDialog.getOpenFileName(
            self, "Select atomic structure", "",
            "Structure files (*.xyz *.cif *.extxyz *.vasp *.poscar)"
        )
        if not filename:
            return
        try:
            atoms = load_structure(filename)
            other_role = "final" if role == "initial" else "initial"
            existing_path = self.project.get_structure_path(other_role)
            if existing_path is not None and existing_path.suffix.lower() != Path(filename).suffix.lower():
                QMessageBox.warning(
                    self, "Incompatible structure format",
                    f"The {other_role} structure uses {existing_path.suffix.upper()}, whereas the {role} structure uses {Path(filename).suffix.upper()}.\n\nBoth structures must use the same format."
                )
                return
            destination = self.project.add_structure(role, filename)
            self.atoms[role] = atoms
            self.atom_mapping = None
            self.atoms.pop("aligned_final", None)
            self.interpolation_images = []
            self._update_structure_panel(role, atoms, destination.name)
            self.mapping_table.setRowCount(0)
            self.comparison_label.setText("Structures changed. Compare and pair the endpoints again.")
            self.update_viewer_choices(preferred_role=role)
            self.update_interpolation_controls()
            if hasattr(self, "calculations_page"):
                self.calculations_page.refresh_interpolation_sources()
            self.statusBar().showMessage(f"{role.capitalize()} structure loaded successfully.")
        except Exception as error:
            QMessageBox.critical(self, "Structure loading error", str(error))

    def _update_structure_panel(self, role, atoms, filename):
        info = get_structure_information(atoms)
        panel = self.initial_panel if role == "initial" else self.final_panel
        volume_text = (
            f"{info['volume']:.3f} Å³"
            if info["volume"] is not None
            else "Not applicable (finite or partially periodic structure)"
        )
        panel.information_label.setText(
            f"File: {filename}\nFormula: {info['formula']}\nAtoms: {info['number_of_atoms']}\n"
            f"Elements: {', '.join(info['elements'])}\nPeriodic: {info['periodic']}\nVolume: {volume_text}"
        )

    def refresh_structures(self):
        for role, panel in (("initial", self.initial_panel), ("final", self.final_panel)):
            path = self.project.get_structure_path(role)
            if path is None:
                panel.information_label.setText("No structure loaded")
                continue
            try:
                atoms = load_structure(path)
                self.atoms[role] = atoms
                self._update_structure_panel(role, atoms, path.name)
            except Exception as error:
                panel.information_label.setText(f"Could not load structure:\n{error}")
        self.compare_structures(show_dialog=False)
        self.update_viewer_choices()

    # ------------------------------------------------------------------
    # Comparison, matching and alignment
    # ------------------------------------------------------------------
    def _require_endpoints(self):
        if "initial" not in self.atoms or "final" not in self.atoms:
            raise ValueError("Load both the initial and final structures first.")

    def compare_structures(self, show_dialog=True):
        try:
            self._require_endpoints()
            initial, final = self.atoms["initial"], self.atoms["final"]
            same_count = len(initial) == len(final)
            same_composition = sorted(initial.get_chemical_symbols()) == sorted(final.get_chemical_symbols())
            same_pbc = np.array_equal(initial.pbc, final.pbc)
            same_cell = np.allclose(initial.cell.array, final.cell.array, atol=1e-6, rtol=0.0)
            lines = [
                f"Initial: {initial.get_chemical_formula()} ({len(initial)} atoms)",
                f"Final: {final.get_chemical_formula()} ({len(final)} atoms)",
                f"Atom count: {'matches' if same_count else 'DIFFERENT'}",
                f"Composition: {'matches' if same_composition else 'DIFFERENT'}",
                f"PBC flags: {'match' if same_pbc else 'DIFFERENT'}",
                f"Unit cell: {'matches' if same_cell else 'DIFFERENT'}",
            ]
            if same_count and same_composition and same_pbc and same_cell:
                lines.append("The endpoints are compatible for atom pairing. Periodic matching requires identical cells.")
            else:
                lines.append("Resolve the differences above before generating a pathway.")
            self.comparison_label.setText("\n".join(lines))
            compatible = same_count and same_composition and same_pbc and (same_cell or not np.any(initial.pbc))
            if show_dialog:
                if compatible:
                    QMessageBox.information(self, "Structure comparison", "The structures are compatible for atom pairing.\n\n" + "\n".join(lines))
                    self.statusBar().showMessage("Structure comparison complete: endpoints are compatible.")
                else:
                    QMessageBox.warning(self, "Structure comparison", "The structures are not yet compatible for interpolation.\n\n" + "\n".join(lines))
                    self.statusBar().showMessage("Structure comparison found differences.")
            return compatible
        except Exception as error:
            self.comparison_label.setText(str(error))
            if show_dialog:
                QMessageBox.warning(self, "Cannot compare structures", str(error))
            return False

    def pair_and_align_structures(self):
        try:
            self._require_endpoints()
            mapping = match_atoms(self.atoms["initial"], self.atoms["final"])
            self.atom_mapping = mapping
            self.atoms["aligned_final"] = mapping.aligned_final
            initial = self.atoms["initial"]
            aligned = mapping.aligned_final
            displacement = initial.get_positions() - aligned.get_positions()
            if np.any(initial.pbc):
                displacement, _ = find_mic(displacement, cell=initial.cell, pbc=initial.pbc)
            distances = np.linalg.norm(displacement, axis=1)
            self.mapping_table.setRowCount(len(initial))
            for i, (final_index, distance) in enumerate(zip(mapping.initial_to_final, distances)):
                values = (str(i), initial[i].symbol, str(final_index), f"{distance:.5f}")
                for column, value in enumerate(values):
                    self.mapping_table.setItem(i, column, QTableWidgetItem(value))
            if mapping.rmsd is None:
                alignment_text = "Periodic structure: atoms reordered into initial atom order; rigid-body rotation is not applied."
            else:
                alignment_text = f"Rigid-body alignment RMSD: {mapping.rmsd:.6f} Å"
            self.comparison_label.setText(
                f"Atom pairing successful. Matched {len(initial)} atoms.\n"
                f"Mapping is initial atom index → original final atom index.\n{alignment_text}"
            )
            self.update_viewer_choices(preferred_role="aligned_final")
            self.update_interpolation_controls()
            self.statusBar().showMessage("Atom pairing and alignment complete.")
        except Exception as error:
            self.atom_mapping = None
            self.atoms.pop("aligned_final", None)
            self.update_viewer_choices()
            self.update_interpolation_controls()
            QMessageBox.critical(self, "Atom matching failed", str(error))
            self.statusBar().showMessage("Atom pairing failed.")

    # ------------------------------------------------------------------
    # Structure viewer and atom selection
    # ------------------------------------------------------------------
    def update_viewer_choices(self, preferred_role=None):
        previous = self.structure_selector.currentData() if hasattr(self, "structure_selector") else None
        if preferred_role is None:
            preferred_role = previous
        if not hasattr(self, "structure_selector"):
            return
        choices = [("Initial structure", "initial"), ("Final structure", "final"), ("Aligned final", "aligned_final")]
        self.structure_selector.blockSignals(True)
        self.structure_selector.clear()
        available = []
        for label, key in choices:
            if key in self.atoms:
                self.structure_selector.addItem(label, key)
                available.append(key)
        if not available:
            self.structure_selector.addItem("No structures available", None)
        target = available.index(preferred_role) if preferred_role in available else 0
        self.structure_selector.setCurrentIndex(target)
        self.structure_selector.blockSignals(False)
        self.display_selected_structure()

    def display_selected_structure(self, index=None):
        if not hasattr(self, "structure_selector"):
            return
        role = self.structure_selector.currentData()
        if role is None or role not in self.atoms:
            self.viewer.clear()
            return
        atoms = self.atoms[role]
        self.viewer.set_structure(atoms)
        self.statusBar().showMessage(f"Displaying {role.replace('_', ' ')}: {atoms.get_chemical_formula()} ({len(atoms)} atoms)")

    def update_atom_information(self, information):
        if not information:
            self.atom_information_label.setText("No atom selected")
            return
        self.atom_information_label.setText(
            f"Selected atom: {information['index']}\nElement: {information['element']}\n"
            f"Atomic number: {information['atomic_number']}\nX: {information['x']:.4f} Å\n"
            f"Y: {information['y']:.4f} Å\nZ: {information['z']:.4f} Å\n"
            f"Periodic structure: {'Yes' if information['periodic'] else 'No'}"
        )

    # ------------------------------------------------------------------
    # Interpolation generation, browsing and export
    # ------------------------------------------------------------------
    def update_interpolation_controls(self):
        ready = self.project is not None and "initial" in self.atoms and self.atom_mapping is not None
        if hasattr(self, "generate_button"):
            self.generate_button.setEnabled(ready)
            self.export_selected_button.setEnabled(bool(self.interpolation_images))
            self.export_all_button.setEnabled(bool(self.interpolation_images))

    def generate_interpolation(self):
        try:
            self._require_endpoints()
            if self.atom_mapping is None:
                raise ValueError("Pair and align the atoms in the Structures tab before interpolation.")
            count = self.image_count_spin.value()
            method = self.interpolation_method_combo.currentData()
            self.interpolation_images = interpolate_structures(
                self.atoms["initial"], self.atom_mapping.aligned_final,
                method=method, n_intermediate=count, mic=True
            )
            self.image_selector.blockSignals(True)
            self.image_selector.clear()
            for i in range(len(self.interpolation_images)):
                if i == 0:
                    label = "Initial (0%)"
                elif i == len(self.interpolation_images) - 1:
                    label = "Final (100%)"
                else:
                    label = f"Image {i} ({100 * i / (len(self.interpolation_images) - 1):.1f}%)"
                self.image_selector.addItem(label, i)
            self.image_selector.blockSignals(False)
            self.image_slider.blockSignals(True)
            self.image_slider.setRange(0, len(self.interpolation_images) - 1)
            self.image_slider.setValue(0)
            self.image_slider.blockSignals(False)
            self.interpolation_status.setText(
                f"Generated {count} intermediate images ({len(self.interpolation_images)} total including endpoints). "
                f"Method: {method}. This is a geometric interpolation, not an energy-optimised reaction path."
            )
            self.display_interpolation_image(0)
            self.update_interpolation_controls()
            if hasattr(self, "calculations_page"):
                self.calculations_page.refresh_interpolation_sources()
            self.statusBar().showMessage("Interpolation generated successfully.")
        except Exception as error:
            QMessageBox.critical(self, "Interpolation failed", str(error))
            self.interpolation_status.setText(f"Interpolation failed: {error}")

    def select_interpolation_image(self, index):
        if index < 0 or not self.interpolation_images:
            return
        image_index = self.image_selector.itemData(index)
        if image_index is not None:
            self.image_slider.blockSignals(True)
            self.image_slider.setValue(image_index)
            self.image_slider.blockSignals(False)
            self.display_interpolation_image(image_index)

    def select_interpolation_slider(self, image_index):
        if not self.interpolation_images:
            return
        self.image_selector.blockSignals(True)
        self.image_selector.setCurrentIndex(image_index)
        self.image_selector.blockSignals(False)
        self.display_interpolation_image(image_index)

    def display_interpolation_image(self, image_index):
        if not self.interpolation_images or not 0 <= image_index < len(self.interpolation_images):
            return
        atoms = self.interpolation_images[image_index]
        self.interpolation_viewer.set_structure(atoms)
        self.image_counter.setText(f"{image_index + 1} / {len(self.interpolation_images)}")
        self.interpolation_atom_info.setText(
            f"Image {image_index + 1} of {len(self.interpolation_images)} | "
            f"{atoms.get_chemical_formula()} | {len(atoms)} atoms"
        )

    def update_interpolation_atom_information(self, information):
        if not information:
            if self.interpolation_images:
                self.interpolation_atom_info.setText("No atom selected")
            return
        self.interpolation_atom_info.setText(
            f"Selected atom: {information['index']} | {information['element']} | "
            f"({information['x']:.4f}, {information['y']:.4f}, {information['z']:.4f}) Å"
        )


    def export_current_image(self):
        if not self.interpolation_images:
            return

        filename, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Export current structure",
            "intermediate.extxyz",
            "Extended XYZ (*.extxyz);;XYZ (*.xyz);;CIF (*.cif);;VASP (*.vasp)"
        )

        if not filename:
            return

        # Determine ASE format from the selected file filter
        format_map = {
            "Extended XYZ (*.extxyz)": "extxyz",
            "XYZ (*.xyz)": "xyz",
            "CIF (*.cif)": "cif",
            "VASP (*.vasp)": "vasp"
        }

        try:
            image_index = self.image_slider.value()
            selected_format = format_map[selected_filter]

            # Ensure the filename has the appropriate extension
            extension_map = {
                "extxyz": ".extxyz",
                "xyz": ".xyz",
                "cif": ".cif",
                "vasp": ".vasp"
            }

            extension = extension_map[selected_format]

            if not filename.lower().endswith(extension):
                filename += extension

            write(filename, self.interpolation_images[image_index], format=selected_format)
            self.statusBar().showMessage(f"Exported image {image_index + 1} to {filename}")

        except Exception as error:
            QMessageBox.critical(self, "Export failed", str(error))



    def export_all_images(self):
        if not self.interpolation_images:
            return

        filename, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Export all structures",
            "interpolation.extxyz",
            "Extended XYZ (*.extxyz);;XYZ (*.xyz);;CIF (*.cif);;VASP (*.vasp)"
        )

        if not filename:
            return

        format_map = {
            "Extended XYZ (*.extxyz)": "extxyz",
            "XYZ (*.xyz)": "xyz",
            "CIF (*.cif)": "cif",
            "VASP (*.vasp)": "vasp"
        }

        extension_map = {
            "extxyz": ".extxyz",
            "xyz": ".xyz",
            "cif": ".cif",
            "vasp": ".vasp"
        }

        try:
            selected_format = format_map[selected_filter]
            extension = extension_map[selected_format]

            if not filename.lower().endswith(extension):
                filename += extension

            write(filename, self.interpolation_images, format=selected_format)
            self.statusBar().showMessage(f"Exported all {len(self.interpolation_images)} images to {filename}")
            QMessageBox.information(self, "Export complete", f"All images were exported to:\n{filename}")

        except Exception as error:
            QMessageBox.critical(self, "Export failed", str(error))



    def _build_info_page(self):
        page, layout = self._page_shell("Info",)
        browser = QTextBrowser()
        browser.setOpenExternalLinks(True)

        html = """
        <html>
        <head>
            <style>
                body {
                    font-family: Arial, sans-serif;
                    font-size: 14px;
                    color: palette(text);
                    margin: 20px;
                }
                h1 {
                    font-size: 26px;
                    color: #4682B4;
                }
                h2 {
                    font-size: 19px;
                    color: #4682B4;
                    margin-top: 24px;
                }
                h3 {
                    font-size: 15px;
                    color: #4682B4;
                }
                p {
                    line-height: 1.5;
                    color: #4682B4;
                }
                img {
                    margin: 15px 0;
                }
            </style>
        </head>

        <body>

        <h1>Welcome to HEKATE</h1>

        <h2>HERFD-XANES spectroscopy Kinetic Analysis via Theoretical Evolution</h2>
        
        <img src="documentation/terracotta_bell_crater.png" width="500">

        <p>
        Named after the Greek goddess of the crossroads, magic and night to continue the established tradition of using names from the Greek mythology to analyse XAS data, 
        this code aims at enhancing interpretation of Spectroscopy data by providing a reliable, dependable and maintainable platform for an advanced analysis that combines
        generating the structural changes across chemical reactions, performing refinement steps and simulating in HPC environment to retrieve theoretical XAS results through a minimal learning curve. 
        </p>

        <p>
        HEKATE provides an integrated environment for structure
        manipulation, pathway generation, machine-learning-based
        geometry optimisation and X-ray spectroscopy calculations.
        </p>

        <h2>Main capabilities</h2>

        <h3>Structures and interpolation</h3>
        <p>
        Load, visualise, align and interpolate atomistic structures.
        </p>

        <h3>Optimisation (Optional)</h3>
        <p>
        Perform geometry relaxation using Machine-Learning Interatomic Potentials within MACE.
        </p>

        <h3>XAS calculations and analysis</h3>
        <p>
        Generate FDMNES and ORCA inputs for local calculations or HPC jobs and compare simulated spectra.
        </p>

        <p>
        Copyright 2026 - Matteo Aramini
        </p>

        </body>
        </html>
        """

        browser.setHtml(html)
        layout.addWidget(browser)
        return page
