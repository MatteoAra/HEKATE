import json
import os
import shutil
import shlex
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from ase.io import read, write
from PyQt6.QtCore import Qt, QProcess, QProcessEnvironment
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QGroupBox, QLabel,
    QPushButton, QComboBox, QLineEdit, QFileDialog, QDoubleSpinBox,
    QSpinBox, QTextEdit, QMessageBox, QSplitter, QCheckBox, QScrollArea
)

from engines.fdmnes.input_generator import FDMNESInputOptions, generate_fdmnes_input
from engines.orca.input_generator import ORCAInputOptions, generate_orca_input
from execution.script_generator import generate_local_script, generate_slurm_script


class CalculationPanel(QWidget):
    """Input-generation workspace. Calculation execution is deliberately decoupled."""

    def __init__(self, main_window):
        super().__init__(main_window)
        self.main_window = main_window
        self._build_ui()
        self._orca_workflow_changed()
        self._engine_changed()
        self.process = None
        self._batch_queue = []

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(12)
        title = QLabel("Calculations")
        title.setObjectName("title")
        root.addWidget(title)
        intro = QLabel(
            "Prepare FDMNES inputs for periodic crystals and ORCA inputs for finite XYZ clusters. "
            "Run locally with your installed executable, or prepare portable Slurm job folders for HPC."
        )
        intro.setWordWrap(True)
        intro.setObjectName("subtitle")
        root.addWidget(intro)

        split = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)

        source_group = QGroupBox("Calculation structure")
        source_form = QFormLayout(source_group)
        self.engine_combo = QComboBox()
        self.engine_combo.addItems(["FDMNES — periodic crystal", "ORCA — XYZ cluster"])
        self.engine_combo.currentIndexChanged.connect(self._engine_changed)
        source_form.addRow("Engine", self.engine_combo)
        self.structure_source = QComboBox()
        self.structure_source.addItems(["Project initial structure", "Project final structure", "Interpolation image", "Browse file…"])
        self.structure_source.currentIndexChanged.connect(self._source_changed)
        source_form.addRow("Structure", self.structure_source)
        self.interpolation_image_combo = QComboBox()
        self.interpolation_image_combo.setEnabled(False)
        self.interpolation_image_combo.currentIndexChanged.connect(self._interpolation_image_changed)
        source_form.addRow("Pathway image", self.interpolation_image_combo)
        self.structure_path = QLineEdit()
        self.structure_path.setReadOnly(True)
        source_form.addRow("Selected file", self.structure_path)
        left_layout.addWidget(source_group)

        self.fdmnes_group = QGroupBox("FDMNES XANES settings — fully 3D-periodic crystals")
        fform = QFormLayout(self.fdmnes_group)
        self.fdmnes_absorbers = QLineEdit("1")
        self.fdmnes_absorbers.setToolTip("Comma-separated, 1-based atom indices from the selected structure.")
        fform.addRow("Absorbing atom indices", self.fdmnes_absorbers)
        self.fdmnes_edge = QComboBox()
        self.fdmnes_edge.addItems(["K", "L1", "L2", "L3", "L23"])
        fform.addRow("Absorption edge", self.fdmnes_edge)
        self.fdmnes_radius = self._double(5.0, 0.5, 20.0, 0.1)
        fform.addRow("Cluster radius (Å)", self.fdmnes_radius)
        self.fdmnes_emin = self._double(-5.0, -100.0, 500.0, 1.0)
        self.fdmnes_emax = self._double(60.0, -99.0, 2000.0, 1.0)
        self.fdmnes_step = self._double(0.5, 0.01, 20.0, 0.1)
        fform.addRow("Energy minimum (eV)", self.fdmnes_emin)
        fform.addRow("Energy maximum (eV)", self.fdmnes_emax)
        fform.addRow("Energy step (eV)", self.fdmnes_step)
        left_layout.addWidget(self.fdmnes_group)

        self.orca_group = QGroupBox("ORCA cluster calculation settings")
        oform = QFormLayout(self.orca_group)
        self.orca_workflow = QComboBox()
        self.orca_workflow.addItems([
            "Single-point DFT", "TD-DFT", "K-edge XAS (TD-DFT)",
            "L-edge XAS (ROCIS)", "XES (SGS-DFT)",
            "RIXS (custom input)", "Custom ORCA input"
        ])
        self.orca_workflow.currentIndexChanged.connect(self._orca_workflow_changed)
        oform.addRow("Workflow", self.orca_workflow)
        self.orca_functional = QLineEdit("PBE0")
        oform.addRow("Functional", self.orca_functional)
        self.orca_basis = QLineEdit("def2-SVP")
        oform.addRow("Basis set", self.orca_basis)
        self.orca_additional_keywords = QLineEdit()
        self.orca_additional_keywords.setPlaceholderText("Optional ORCA method keywords, e.g. X2C x2c/J AutoAux")
        oform.addRow("Additional method keywords", self.orca_additional_keywords)
        self.orca_additional_keywords_label = oform.labelForField(self.orca_additional_keywords)
        self.orca_charge = QSpinBox(); self.orca_charge.setRange(-20, 20)
        oform.addRow("Charge", self.orca_charge)
        self.orca_multiplicity = QSpinBox(); self.orca_multiplicity.setRange(1, 20); self.orca_multiplicity.setValue(1)
        oform.addRow("Multiplicity", self.orca_multiplicity)
        self.orca_nprocs = QSpinBox(); self.orca_nprocs.setRange(1, 1024); self.orca_nprocs.setValue(4)
        oform.addRow("CPU cores", self.orca_nprocs)
        self.orca_maxcore = QSpinBox(); self.orca_maxcore.setRange(100, 100000); self.orca_maxcore.setValue(2000); self.orca_maxcore.setSingleStep(500)
        oform.addRow("MaxCore (MB per core)", self.orca_maxcore)
        self.orca_nroots = QSpinBox(); self.orca_nroots.setRange(1, 10000); self.orca_nroots.setValue(20)
        self.orca_nroots_label = QLabel("Excited-state roots")
        oform.addRow(self.orca_nroots_label, self.orca_nroots)
        self.orca_frequency = QCheckBox("Calculate ground-state vibrational frequencies (Freq)")
        oform.addRow(self.orca_frequency)
        self.orca_excited_population = QCheckBox("TD-DFT excited-state population analysis (UPOP)")
        oform.addRow(self.orca_excited_population)

        self.orca_target_group = QGroupBox("Absorbing / emitting centre")
        target_form = QFormLayout(self.orca_target_group)
        self.orca_absorber = QSpinBox(); self.orca_absorber.setRange(1, 100000); self.orca_absorber.setValue(1)
        target_form.addRow("Atom index (1-based)", self.orca_absorber)
        target_note = QLabel("Identifies the centre in calculation metadata. ORCA orbital indices must still be assigned from the ground-state MO analysis.")
        target_note.setWordWrap(True)
        target_form.addRow(target_note)
        oform.addRow(self.orca_target_group)

        self.orca_kedge_group = QGroupBox("K-edge XAS — TD-DFT")
        kform = QFormLayout(self.orca_kedge_group)
        self.orca_orbwin_first = QLineEdit()
        self.orca_orbwin_first.setPlaceholderText("e.g. 15")
        self.orca_orbwin_last = QLineEdit()
        self.orca_orbwin_last.setPlaceholderText("e.g. 15")
        k_orb_row = QHBoxLayout(); k_orb_row.addWidget(self.orca_orbwin_first); k_orb_row.addWidget(QLabel("to")); k_orb_row.addWidget(self.orca_orbwin_last)
        k_orb_wrap = QWidget(); k_orb_wrap.setLayout(k_orb_row)
        kform.addRow("OrbWin donor MO range (ORCA MO indices)", k_orb_wrap)
        self.orca_xasloc_enabled = QCheckBox("Use XASLoc to localize a group of equivalent core orbitals")
        self.orca_xasloc_enabled.toggled.connect(self._xasloc_changed)
        kform.addRow(self.orca_xasloc_enabled)
        self.orca_xasloc_first = QLineEdit(); self.orca_xasloc_first.setPlaceholderText("First MO")
        self.orca_xasloc_last = QLineEdit(); self.orca_xasloc_last.setPlaceholderText("Last MO")
        xasloc_row = QHBoxLayout(); xasloc_row.addWidget(self.orca_xasloc_first); xasloc_row.addWidget(QLabel("to")); xasloc_row.addWidget(self.orca_xasloc_last)
        xasloc_wrap = QWidget(); xasloc_wrap.setLayout(xasloc_row)
        kform.addRow("XASLoc MO range (ORCA MO indices)", xasloc_wrap)
        k_note = QLabel("OrbWin selects the core donor orbital(s). XASLoc is optional and is intended for localizing equivalent core orbitals before selecting the donor with OrbWin.")
        k_note.setWordWrap(True)
        kform.addRow(k_note)
        oform.addRow(self.orca_kedge_group)

        self.orca_rocis_group = QGroupBox("L-edge XAS — ROCIS (high-spin ROHF reference)")
        rform = QFormLayout(self.orca_rocis_group)
        self.orca_rocis_orbwin = QLineEdit()
        self.orca_rocis_orbwin.setPlaceholderText("occupied-start,occupied-end,virtual-start,virtual-end")
        rform.addRow("ROCIS OrbWin (4 ORCA MO indices)", self.orca_rocis_orbwin)
        self.orca_rohf_nel = QSpinBox(); self.orca_rohf_nel.setRange(0, 100); self.orca_rohf_nel.setValue(0)
        rform.addRow("ROHF_NEL[1]", self.orca_rohf_nel)
        self.orca_rocis_soc = QCheckBox("Include spin–orbit coupling (SOC)"); self.orca_rocis_soc.setChecked(True)
        rform.addRow(self.orca_rocis_soc)
        self.orca_rocis_higher = QCheckBox("Include higher-spin multiplicity roots (DoHigherMult)"); self.orca_rocis_higher.setChecked(True)
        rform.addRow(self.orca_rocis_higher)
        self.orca_rocis_lower = QCheckBox("Include lower-spin multiplicity roots (DoLowerMult)"); self.orca_rocis_lower.setChecked(True)
        rform.addRow(self.orca_rocis_lower)
        r_note = QLabel("This structured template follows the ORCA 6.1 high-spin ROHF/ROCIS L-edge route. Set ROHF_NEL[1] and the four OrbWin indices from a validated reference calculation. Use Custom ORCA input for low-spin or user-CSF references.")
        r_note.setWordWrap(True)
        rform.addRow(r_note)
        oform.addRow(self.orca_rocis_group)

        self.orca_xes_group = QGroupBox("XES — SGS-DFT")
        xform = QFormLayout(self.orca_xes_group)
        self.orca_xes_core_orb = QLineEdit()
        self.orca_xes_core_orb.setPlaceholderText("Enter alpha,beta MO indices")
        xform.addRow("CoreOrb (alpha,beta ORCA MO indices)", self.orca_xes_core_orb)
        self.orca_xes_orb_op = QLineEdit("0,1")
        xform.addRow("OrbOp (0=alpha, 1=beta)", self.orca_xes_orb_op)
        self.orca_xes_core_orb_soc = QLineEdit()
        self.orca_xes_core_orb_soc.setPlaceholderText("Enter alpha,beta MO indices")
        xform.addRow("CoreOrbSOC (alpha,beta)", self.orca_xes_core_orb_soc)
        self.orca_xes_do_soc = QCheckBox("Calculate SOC-corrected spectra"); self.orca_xes_do_soc.setChecked(True)
        xform.addRow(self.orca_xes_do_soc)
        self.orca_xes_do_xas = QCheckBox("Also calculate XAS (DoXAS)")
        xform.addRow(self.orca_xes_do_xas)
        self.orca_xes_dipole = QCheckBox("Calculate dipole-length intensities"); self.orca_xes_dipole.setChecked(True)
        xform.addRow(self.orca_xes_dipole)
        self.orca_xes_semiclassical = QCheckBox("Calculate full semiclassical intensities"); self.orca_xes_semiclassical.setChecked(True)
        xform.addRow(self.orca_xes_semiclassical)
        x_note = QLabel("CoreOrb / OrbOp / CoreOrbSOC are ORCA MO/operator indices, not atom indices. Enter the indices from the ORCA MO analysis; HEKATE deliberately does not guess them. This SGS-DFT route can produce mainline (Kα/Kβ) and valence-to-core contributions from the selected core orbital; they are not separate on/off switches in this template. ORCA cautions that complex transition-metal mainline multiplets may require wavefunction-based methods.")
        x_note.setWordWrap(True)
        xform.addRow(x_note)
        oform.addRow(self.orca_xes_group)

        self.orca_custom = QTextEdit()
        self.orca_custom.setPlaceholderText("Paste a user-validated ORCA input header/blocks. HEKATE appends resource settings and the finite-cluster XYZ geometry.")
        self.orca_custom.setMaximumHeight(100)
        oform.addRow("Custom input header", self.orca_custom)
        self.orca_custom_label = oform.labelForField(self.orca_custom)
        left_layout.addWidget(self.orca_group)
        left_layout.addStretch()
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setWidget(left)
        split.addWidget(left_scroll)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        execution_group = QGroupBox("Run locally or prepare for HPC")
        eform = QFormLayout(execution_group)
        self.fdmnes_executable = QLineEdit()
        self.fdmnes_executable.setPlaceholderText(r"Full path to fdmnes.exe / fdmnes")
        fdmnes_browse = QPushButton("Browse…")
        fdmnes_browse.clicked.connect(lambda: self._browse_executable(self.fdmnes_executable))
        fdmnes_row = QHBoxLayout(); fdmnes_row.addWidget(self.fdmnes_executable); fdmnes_row.addWidget(fdmnes_browse)
        fdmnes_wrap = QWidget(); fdmnes_wrap.setLayout(fdmnes_row)
        eform.addRow("Local FDMNES executable", fdmnes_wrap)
        self.orca_executable = QLineEdit()
        self.orca_executable.setPlaceholderText(r"Full path to orca.exe / orca")
        orca_browse = QPushButton("Browse…")
        orca_browse.clicked.connect(lambda: self._browse_executable(self.orca_executable))
        orca_row = QHBoxLayout(); orca_row.addWidget(self.orca_executable); orca_row.addWidget(orca_browse)
        orca_wrap = QWidget(); orca_wrap.setLayout(orca_row)
        eform.addRow("Local ORCA executable", orca_wrap)
        self.hpc_module = QLineEdit("module load global/cluster")
        eform.addRow("HPC setup command", self.hpc_module)
        self.hpc_engine_module = QLineEdit()
        self.hpc_engine_module.setPlaceholderText("Optional: module load orca/<version> or FDMNES module")
        eform.addRow("Engine module command", self.hpc_engine_module)
        self.hpc_executable = QLineEdit()
        self.hpc_executable.setPlaceholderText("Command available on cluster, e.g. orca or fdmnes")
        eform.addRow("HPC executable command", self.hpc_executable)
        self.hpc_partition = QLineEdit(); self.hpc_partition.setPlaceholderText("Optional Slurm partition")
        eform.addRow("Slurm partition", self.hpc_partition)
        self.hpc_account = QLineEdit(); self.hpc_account.setPlaceholderText("Optional Slurm account")
        eform.addRow("Slurm account", self.hpc_account)
        self.hpc_time = QLineEdit("01:00:00")
        eform.addRow("Time limit (HH:MM:SS)", self.hpc_time)
        self.hpc_tasks = QSpinBox(); self.hpc_tasks.setRange(1, 4096); self.hpc_tasks.setValue(1)
        eform.addRow("FDMNES Slurm tasks", self.hpc_tasks)
        right_layout.addWidget(execution_group)

        self.orca_post_group = QGroupBox("ORCA spectrum post-processing after successful calculation")
        pform = QFormLayout(self.orca_post_group)
        self.orca_mapspc_enabled = QCheckBox("Run orca_mapspc automatically after ORCA")
        self.orca_mapspc_enabled.setChecked(True)
        pform.addRow(self.orca_mapspc_enabled)
        self.orca_mapspc_executable = QLineEdit("orca_mapspc")
        self.orca_mapspc_executable.setToolTip("Executable name on PATH or full path to orca_mapspc on the HPC system.")
        pform.addRow("orca_mapspc executable", self.orca_mapspc_executable)
        self.orca_mapspc_type = QComboBox()
        self.orca_mapspc_type.addItems(["ABSQ", "ABS", "XASQ", "XAS", "XASSOC", "SOCABSQ"])
        pform.addRow("Spectrum type", self.orca_mapspc_type)
        self.orca_mapspc_emin = self._double(7000.0, -100000.0, 100000.0, 10.0)
        self.orca_mapspc_emax = self._double(17150.0, -100000.0, 100000.0, 10.0)
        self.orca_mapspc_width = self._double(1.5, 0.001, 1000.0, 0.1)
        self.orca_mapspc_points = QSpinBox(); self.orca_mapspc_points.setRange(10, 1000000); self.orca_mapspc_points.setValue(1500)
        pform.addRow("Energy minimum (eV)", self.orca_mapspc_emin)
        pform.addRow("Energy maximum (eV)", self.orca_mapspc_emax)
        pform.addRow("Broadening FWHM (eV)", self.orca_mapspc_width)
        pform.addRow("Number of points", self.orca_mapspc_points)
        right_layout.addWidget(self.orca_post_group)

        self.status = QLabel("No calculation input generated yet.")
        self.status.setWordWrap(True)
        self.status.setObjectName("panel")
        self.status.setStyleSheet("padding: 10px;")
        right_layout.addWidget(self.status)
        right_layout.addStretch()
        split.addWidget(right)
        split.setSizes([760, 520])
        root.addWidget(split, 1)

        actions = QHBoxLayout()
        self.generate_button = QPushButton("Generate input files")
        self.generate_button.clicked.connect(self.generate_inputs)
        actions.addWidget(self.generate_button)
        self.generate_pathway_button = QPushButton("Generate inputs for all intermediate images")
        self.generate_pathway_button.clicked.connect(self.generate_all_intermediate_inputs)
        self.generate_pathway_button.setEnabled(False)
        actions.addWidget(self.generate_pathway_button)
        self.run_local_button = QPushButton("Run calculation locally")
        self.run_local_button.clicked.connect(self.run_local_calculation)
        self.run_local_button.setEnabled(False)
        actions.addWidget(self.run_local_button)
        self.script_button = QPushButton("Generate Slurm scripts")
        self.script_button.clicked.connect(self.generate_script)
        self.script_button.setEnabled(False)
        actions.addWidget(self.script_button)
        actions.addStretch()
        root.addLayout(actions)
        self.last_calculation_dir = None
        self.last_calculation_batch_dir = None
        self.last_engine = None

    @staticmethod
    def _double(value, minimum, maximum, step):
        spin = QDoubleSpinBox(); spin.setRange(minimum, maximum); spin.setDecimals(3); spin.setSingleStep(step); spin.setValue(value)
        return spin

    def _engine_changed(self):
        is_fdmnes = self.engine_combo.currentIndex() == 0
        self.fdmnes_group.setVisible(is_fdmnes)
        self.orca_group.setVisible(not is_fdmnes)
        self.fdmnes_executable.parentWidget().setVisible(is_fdmnes)
        self.orca_executable.parentWidget().setVisible(not is_fdmnes)
        self.orca_post_group.setVisible(not is_fdmnes)
        self.hpc_tasks.setEnabled(is_fdmnes)
        self._source_changed()

    def _source_changed(self):
        selection = self.structure_source.currentText()
        is_interpolation = selection == "Interpolation image"
        self.interpolation_image_combo.setVisible(is_interpolation)
        self.interpolation_image_combo.setEnabled(is_interpolation and self.interpolation_image_combo.count() > 0)
        if selection == "Browse file…":
            self.structure_path.clear()
            self.browse_structure()
            return
        if is_interpolation:
            self._interpolation_image_changed()
            return
        self.structure_path.clear()
        project = self.main_window.project
        if project is None:
            return
        role = "initial" if selection == "Project initial structure" else "final"
        path = project.get_structure_path(role)
        if path and path.exists():
            self.structure_path.setText(str(path))

    def _interpolation_image_changed(self, *_):
        if self.structure_source.currentText() != "Interpolation image":
            return
        index = self.interpolation_image_combo.currentData()
        images = getattr(self.main_window, "interpolation_images", [])
        if index is None or not 0 <= index < len(images):
            self.structure_path.setText("No interpolation images available")
            return
        self.structure_path.setText(f"In-memory pathway image {index + 1} (not yet exported)")

    def refresh_interpolation_sources(self):
        """Refresh pathway-image choices without exporting or modifying the images."""
        current = self.interpolation_image_combo.currentData()
        images = getattr(self.main_window, "interpolation_images", [])
        self.interpolation_image_combo.blockSignals(True)
        self.interpolation_image_combo.clear()
        for index in range(len(images)):
            if index == 0:
                label = "Initial endpoint (0%)"
            elif index == len(images) - 1:
                label = "Final endpoint (100%)"
            else:
                percent = 100.0 * index / (len(images) - 1) if len(images) > 1 else 0.0
                label = f"Intermediate image {index} ({percent:.1f}%)"
            self.interpolation_image_combo.addItem(label, index)
        if current is not None:
            restored = self.interpolation_image_combo.findData(current)
            if restored >= 0:
                self.interpolation_image_combo.setCurrentIndex(restored)
        self.interpolation_image_combo.blockSignals(False)
        self.interpolation_image_combo.setEnabled(
            self.structure_source.currentText() == "Interpolation image" and bool(images)
        )
        self.generate_pathway_button.setEnabled(len(images) > 2 and self.main_window.project is not None)
        if self.structure_source.currentText() == "Interpolation image":
            self._interpolation_image_changed()

    def refresh_project_sources(self):
        self.last_calculation_dir = None
        self.last_calculation_batch_dir = None
        self.last_engine = None
        self.script_button.setEnabled(False)
        self.run_local_button.setEnabled(False)
        self.refresh_interpolation_sources()
        if self.structure_source.currentText() in {"Project initial structure", "Project final structure"}:
            self._source_changed()

    def browse_structure(self):
        is_fdmnes = self.engine_combo.currentIndex() == 0
        filters = "Periodic structures (*.cif *.vasp *.poscar *.extxyz *.xyz);;All files (*)" if is_fdmnes else "XYZ clusters (*.xyz *.extxyz);;All files (*)"
        filename, _ = QFileDialog.getOpenFileName(self, "Select calculation structure", "", filters)
        if filename:
            self.structure_path.setText(filename)

    def _orca_workflow_changed(self):
        workflow = self.orca_workflow.currentText()
        is_custom = workflow in {"Custom ORCA input", "RIXS (custom input)"}
        is_k = workflow == "K-edge XAS (TD-DFT)"
        is_l = workflow == "L-edge XAS (ROCIS)"
        is_xes = workflow == "XES (SGS-DFT)"
        is_spectroscopy = is_k or is_l or is_xes
        self.orca_custom.setEnabled(is_custom)
        self.orca_custom.setVisible(is_custom)
        self.orca_custom_label.setVisible(is_custom)
        self.orca_target_group.setVisible(is_spectroscopy)
        self.orca_kedge_group.setVisible(is_k)
        self.orca_rocis_group.setVisible(is_l)
        self.orca_xes_group.setVisible(is_xes)
        self.orca_nroots.setEnabled(workflow in {"TD-DFT", "K-edge XAS (TD-DFT)", "L-edge XAS (ROCIS)"})
        self.orca_nroots_label.setText("ROCIS roots" if is_l else "Excited-state roots")
        self.orca_frequency.setEnabled(workflow == "Single-point DFT")
        self.orca_excited_population.setEnabled(workflow == "TD-DFT")
        self.orca_additional_keywords.setEnabled(not is_custom)
        self.orca_additional_keywords.setVisible(not is_custom)
        if self.orca_additional_keywords_label is not None:
            self.orca_additional_keywords_label.setVisible(not is_custom)
        self._xasloc_changed(self.orca_xasloc_enabled.isChecked())
        if is_l:
            self.status.setText("ORCA 6.1 ROCIS input will use a high-spin ROHF reference. Verify the charge, multiplicity, ROHF_NEL[1], orbital window and basis/relativistic settings before execution.")
        elif is_xes:
            self.status.setText("ORCA 6.1 SGS-DFT XES input selected. Verify CoreOrb/OrbOp/CoreOrbSOC from the ORCA MO analysis and choose a suitable all-electron/relativistic basis.")
        elif workflow == "RIXS (custom input)":
            self.status.setText("RIXS remains an advanced user-validated ORCA input workflow. HEKATE will not invent a generic RIXS state/orbital setup.")

    def _xasloc_changed(self, enabled):
        if hasattr(self, "orca_xasloc_first"):
            self.orca_xasloc_first.setEnabled(bool(enabled) and self.orca_kedge_group.isVisible())
            self.orca_xasloc_last.setEnabled(bool(enabled) and self.orca_kedge_group.isVisible())

    @staticmethod
    def _optional_orbital_index(line_edit, label):
        value = line_edit.text().strip()
        if not value:
            return None
        try:
            return int(value)
        except ValueError as exc:
            raise ValueError(f"{label} must be an integer orbital index.") from exc

    def _browse_executable(self, line_edit):
        filename, _ = QFileDialog.getOpenFileName(self, "Select executable", line_edit.text().strip())
        if filename:
            line_edit.setText(filename)

    def _read_atoms(self):
        """Return (source path, atoms, source label, archival suffix).

        Interpolation images are read directly from MainWindow's in-memory ASE
        Atoms list; they do not need to be exported before calculation setup.
        """
        selection = self.structure_source.currentText()
        if selection == "Interpolation image":
            index = self.interpolation_image_combo.currentData()
            images = getattr(self.main_window, "interpolation_images", [])
            if index is None or not 0 <= index < len(images):
                raise ValueError("Generate an interpolation and select a pathway image first.")
            atoms = images[index].copy()
            label = self.interpolation_image_combo.currentText()
            suffix = ".extxyz"
            source = None
        else:
            filename = self.structure_path.text().strip()
            if not filename:
                raise ValueError("Select a structure file first. Open a project or browse for a structure.")
            path = Path(filename)
            if not path.is_file():
                raise FileNotFoundError(path)
            atoms = read(str(path), index=0)
            source, label, suffix = path, path.name, path.suffix.lower()

        if self.engine_combo.currentIndex() == 0:
            if not all(atoms.pbc):
                raise ValueError("FDMNES currently requires a fully 3D-periodic crystal structure (PBC=True in all three directions).")
        else:
            if suffix not in {".xyz", ".extxyz"}:
                raise ValueError("ORCA is configured for finite XYZ clusters. Select a .xyz or .extxyz file.")
            if any(atoms.pbc):
                raise ValueError(
                    "ORCA cluster input must be non-periodic. This interpolation image is periodic; "
                    "use FDMNES for the periodic structure or prepare a finite XYZ cluster."
                )
        return source, atoms, label, suffix

    def _current_options(self, engine):
        if engine == "FDMNES":
            try:
                indices = [int(x.strip()) for x in self.fdmnes_absorbers.text().split(",") if x.strip()]
            except ValueError:
                raise ValueError("Absorbing atom indices must be comma-separated integers.")
            return FDMNESInputOptions(
                absorber_indices=indices, edge=self.fdmnes_edge.currentText(),
                radius=self.fdmnes_radius.value(), energy_min=self.fdmnes_emin.value(),
                energy_max=self.fdmnes_emax.value(), energy_step=self.fdmnes_step.value()
            )
        workflow = self.orca_workflow.currentText()
        generator_workflow = "RIXS (custom input)" if workflow == "RIXS (custom input)" else workflow
        return ORCAInputOptions(
            workflow=generator_workflow, functional=self.orca_functional.text().strip(),
            basis=self.orca_basis.text().strip(),
            additional_keywords=self.orca_additional_keywords.text().strip(),
            charge=self.orca_charge.value(), multiplicity=self.orca_multiplicity.value(),
            nprocs=self.orca_nprocs.value(), maxcore_mb=self.orca_maxcore.value(),
            nroots=self.orca_nroots.value(), absorber_index=self.orca_absorber.value(),
            orbwin_first=self._optional_orbital_index(self.orca_orbwin_first, "OrbWin first"),
            orbwin_last=self._optional_orbital_index(self.orca_orbwin_last, "OrbWin last"),
            xasloc_enabled=self.orca_xasloc_enabled.isChecked(),
            xasloc_first=self._optional_orbital_index(self.orca_xasloc_first, "XASLoc first"),
            xasloc_last=self._optional_orbital_index(self.orca_xasloc_last, "XASLoc last"),
            rocis_orbwin=self.orca_rocis_orbwin.text().strip(),
            rohf_nel=self.orca_rohf_nel.value() or None,
            rocis_do_soc=self.orca_rocis_soc.isChecked(),
            rocis_do_higher_mult=self.orca_rocis_higher.isChecked(),
            rocis_do_lower_mult=self.orca_rocis_lower.isChecked(),
            xes_core_orb=self.orca_xes_core_orb.text().strip(),
            xes_orb_op=self.orca_xes_orb_op.text().strip(),
            xes_core_orb_soc=self.orca_xes_core_orb_soc.text().strip(),
            xes_do_xas=self.orca_xes_do_xas.isChecked(),
            xes_do_soc=self.orca_xes_do_soc.isChecked(),
            xes_dipole_length=self.orca_xes_dipole.isChecked(),
            xes_full_semiclassical=self.orca_xes_semiclassical.isChecked(),
            custom_header=self.orca_custom.toPlainText(),
            frequency=self.orca_frequency.isChecked(),
            excited_population=self.orca_excited_population.isChecked()
        )

    def _generate_one_calculation(self, project, engine, atoms, source_label,
                                  source_path=None, interpolation_index=None,
                                  parent_folder=None, folder_name=None):
        """Create one independent calculation folder from an ASE Atoms image."""
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        if parent_folder is None:
            folder = project.project_dir / "calculations" / f"{engine.lower()}_{stamp}"
        else:
            folder = parent_folder / folder_name
        folder.mkdir(parents=True, exist_ok=False)
        try:
            if engine == "FDMNES":
                archived_source_name = "source_structure.cif"
                write(str(folder / archived_source_name), atoms, format="cif")
            elif source_path is not None:
                suffix = source_path.suffix.lower() or ".xyz"
                archived_source_name = "source_structure" + suffix
                shutil.copy2(source_path, folder / archived_source_name)
            else:
                image_number = interpolation_index + 1
                archived_source_name = f"interpolation_image_{image_number:03d}.extxyz"
                write(str(folder / archived_source_name), atoms, format="extxyz")

            options = self._current_options(engine)
            if engine == "FDMNES":
                input_path = generate_fdmnes_input(atoms, folder, options)
                workflow = "XANES"
            else:
                workflow = self.orca_workflow.currentText()
                input_path = generate_orca_input(atoms, folder, options)

            metadata = {
                "application": "HighRespect", "engine": engine, "workflow": workflow,
                "settings": asdict(options), "created": datetime.now().isoformat(),
                "source_structure": archived_source_name, "source_description": source_label,
                "source_kind": "interpolation_image" if interpolation_index is not None else "file",
                "interpolation_image_index": interpolation_index,
                "interpolation_image_number": interpolation_index + 1 if interpolation_index is not None else None,
                "atom_count": len(atoms), "formula": atoms.get_chemical_formula(),
                "input_file": input_path.name,
                "generator_workflow": asdict(options).get("workflow", workflow),
                "note": "Input generation only; calculation has not been executed or externally validated."
            }
            (folder / "calculation.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            return folder, metadata
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            raise

    def generate_inputs(self):
        try:
            project = self.main_window.project
            if project is None:
                raise ValueError("Create or open a HighRespect project before generating calculation folders.")
            source, atoms, source_label, _ = self._read_atoms()
            engine = "FDMNES" if self.engine_combo.currentIndex() == 0 else "ORCA"
            source_path = Path(source) if source is not None else None
            image_index = self.interpolation_image_combo.currentData() if source is None else None
            folder, metadata = self._generate_one_calculation(
                project, engine, atoms, source_label, source_path=source_path,
                interpolation_index=image_index
            )
            self.last_calculation_dir = folder
            self.last_calculation_batch_dir = None
            self.last_engine = engine
            self.script_button.setEnabled(True)
            self.run_local_button.setEnabled(True)
            self.status.setText(
                f"Generated {engine} {metadata['workflow']} input in:\n{folder}\n\n"
                f"Structure: {metadata['formula']} ({len(atoms)} atoms). "
                f"Input file: {metadata['input_file']}. No calculation has been run."
            )
            QMessageBox.information(self, "Input generation complete", f"Generated input files successfully.\n\n{folder}")
        except Exception as exc:
            QMessageBox.critical(self, "Input generation failed", str(exc))

    def generate_all_intermediate_inputs(self):
        """Generate one independent calculation for every intermediate image; exclude endpoints."""
        project = self.main_window.project
        images = getattr(self.main_window, "interpolation_images", [])
        if project is None:
            QMessageBox.warning(self, "Pathway calculations", "Create or open a project first.")
            return
        if len(images) < 3:
            QMessageBox.warning(
                self, "Pathway calculations",
                "The interpolation must contain at least one intermediate image between its two endpoints."
            )
            return
        engine = "FDMNES" if self.engine_combo.currentIndex() == 0 else "ORCA"
        if engine == "ORCA" and any(any(image.pbc) for image in images[1:-1]):
            QMessageBox.warning(
                self, "Pathway calculations",
                "The selected interpolation contains periodic images. ORCA is configured for finite, non-periodic XYZ clusters. "
                "Prepare a finite cluster pathway before generating ORCA inputs."
            )
            return

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        batch_folder = project.project_dir / "calculations" / f"{engine.lower()}_pathway_{stamp}"
        try:
            batch_folder.mkdir(parents=True, exist_ok=False)
            created = []
            # Pathway image list contains both endpoints. Only 1..N-2 are intermediate images.
            for index in range(1, len(images) - 1):
                atoms = images[index].copy()
                label = f"Intermediate image {index} ({100.0 * index / (len(images) - 1):.1f}%)"
                folder, metadata = self._generate_one_calculation(
                    project, engine, atoms, label, interpolation_index=index,
                    parent_folder=batch_folder, folder_name=f"image_{index:03d}"
                )
                created.append({
                    "image_index": index, "image_number": index + 1,
                    "folder": folder.name, "formula": metadata["formula"],
                    "atom_count": metadata["atom_count"], "input_file": metadata["input_file"]
                })
            manifest = {
                "application": "HighRespect", "engine": engine,
                "kind": "interpolation_pathway_batch",
                "intermediate_image_count": len(created), "endpoints_included": False,
                "created": datetime.now().isoformat(), "calculations": created
            }
            (batch_folder / "pathway_batch.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            self.last_calculation_dir = None
            self.last_calculation_batch_dir = batch_folder
            self.last_engine = engine
            self.script_button.setEnabled(True)
            self.run_local_button.setEnabled(True)
            self.status.setText(
                f"Generated {len(created)} {engine} calculations for all intermediate images.\n"
                f"Batch folder: {batch_folder}\nThe initial and final endpoints were excluded."
            )
            QMessageBox.information(
                self, "Pathway input generation complete",
                f"Generated {len(created)} separate calculation folders.\n\n{batch_folder}\n\n"
                "Initial and final endpoints were excluded."
            )
        except Exception as exc:
            # Remove incomplete batch folders to avoid presenting a partial pathway as complete.
            shutil.rmtree(batch_folder, ignore_errors=True)
            QMessageBox.critical(self, "Pathway input generation failed", str(exc))

    def _selected_local_executable(self):
        return (self.fdmnes_executable if self.last_engine == "FDMNES" else self.orca_executable).text().strip()

    def run_local_calculation(self):
        if self.process is not None and self.process.state() != QProcess.ProcessState.NotRunning:
            QMessageBox.warning(self, "Calculation running", "A HighRespect calculation is already running.")
            return
        executable = self._selected_local_executable()
        if not executable:
            QMessageBox.warning(self, "Executable required", f"Enter the local {self.last_engine} executable path first.")
            return
        folders = []
        if self.last_calculation_batch_dir is not None:
            manifest = json.loads((self.last_calculation_batch_dir / "pathway_batch.json").read_text(encoding="utf-8"))
            folders = [self.last_calculation_batch_dir / item["folder"] for item in manifest["calculations"]]
        elif self.last_calculation_dir is not None:
            folders = [self.last_calculation_dir]
        if not folders:
            QMessageBox.warning(self, "No calculation", "Generate calculation inputs first.")
            return
        self._batch_queue = list(folders)
        self._local_executable_path = executable
        self._run_next_local()

    def _run_next_local(self):
        if not self._batch_queue:
            self.status.setText(self.status.text() + "\n\nLocal calculation batch finished.")
            self.process = None
            return
        folder = self._batch_queue.pop(0)
        self.process = QProcess(self)
        self.process.setWorkingDirectory(str(folder))
        if self.last_engine == "FDMNES":
            executable_path = Path(self._local_executable_path)
            if executable_path.is_absolute() and executable_path.parent.exists():
                environment = QProcessEnvironment.systemEnvironment()
                current_path = environment.value("PATH", "")
                environment.insert("PATH", str(executable_path.parent) + os.pathsep + current_path)
                self.process.setProcessEnvironment(environment)
        self.process.readyReadStandardOutput.connect(self._read_process_output)
        self.process.readyReadStandardError.connect(self._read_process_error)
        self.process.finished.connect(self._local_process_finished)
        if self.last_engine == "ORCA":
            args = ["orca.inp"]
        else:
            args = []
        self.status.setText(f"Running {self.last_engine} locally in:\n{folder}")
        self.process.start(self._local_executable_path, args)
        if not self.process.waitForStarted(5000):
            error = self.process.errorString()
            self.process = None
            QMessageBox.critical(self, "Could not start calculation", error)
            self._batch_queue.clear()

    def _read_process_output(self):
        if self.process:
            output = bytes(self.process.readAllStandardOutput()).decode(errors="replace")
            if output.strip():
                self.status.setText(self.status.text() + "\n" + output[-3000:])

    def _read_process_error(self):
        if self.process:
            output = bytes(self.process.readAllStandardError()).decode(errors="replace")
            if output.strip():
                self.status.setText(self.status.text() + "\n" + output[-3000:])

    def _local_process_finished(self, exit_code, exit_status):
        if exit_code != 0:
            self.status.setText(self.status.text() + f"\n\nCalculation exited with code {exit_code}; remaining batch stopped.")
            self._batch_queue.clear()
            self.process = None
            return
        self._run_next_local()

    def generate_script(self):
        try:
            if self.last_engine is None:
                raise ValueError("Generate calculation inputs first.")
            executable = self.hpc_executable.text().strip()
            if not executable:
                raise ValueError("Enter the executable command available on the HPC system (for example, orca or fdmnes).")
            settings = {
                "setup_command": self.hpc_module.text().strip(),
                "engine_module_command": self.hpc_engine_module.text().strip(),
                "executable": executable,
                "partition": self.hpc_partition.text().strip(),
                "account": self.hpc_account.text().strip(),
                "time": self.hpc_time.text().strip(),
                "tasks": self.hpc_tasks.value(),
                "orca_nprocs": self.orca_nprocs.value(),
                "orca_mapspc_enabled": self.last_engine == "ORCA" and self.orca_mapspc_enabled.isChecked(),
                "orca_mapspc_executable": self.orca_mapspc_executable.text().strip(),
                "orca_mapspc_type": self.orca_mapspc_type.currentText(),
                "orca_mapspc_energy_min": self.orca_mapspc_emin.value(),
                "orca_mapspc_energy_max": self.orca_mapspc_emax.value(),
                "orca_mapspc_broadening": self.orca_mapspc_width.value(),
                "orca_mapspc_points": self.orca_mapspc_points.value(),
            }
            if self.last_calculation_batch_dir is not None:
                batch_dir = self.last_calculation_batch_dir
                manifest_path = batch_dir / "pathway_batch.json"
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                for item in manifest["calculations"]:
                    generate_slurm_script(batch_dir / item["folder"], self.last_engine, settings)
                master = batch_dir / "submit_all_slurm.sh"
                lines = [
                    "#!/usr/bin/env bash",
                    'cd "$(dirname "$0")"',
                    "",
                    "for image_dir in image_*/; do",
                    "    (",
                    '        cd "$image_dir" || exit 1',
                    '        echo "Submitting ${image_dir}"',
                    '        sbatch --chdir="$PWD" submit_slurm.sh',
                    "    )",
                    "    sleep 1",
                    "done",
                    "",
                    'echo "All jobs submitted."',
                ]
                master.write_text("\n".join(lines) + "\n", encoding="utf-8")
                master.chmod(master.stat().st_mode | 0o111)
                result = f"Generated {len(manifest['calculations'])} per-image Slurm job scripts and submit_all_slurm.sh in:\n{batch_dir}"
            else:
                if self.last_calculation_dir is None:
                    raise ValueError("Generate an input folder first.")
                path = generate_slurm_script(self.last_calculation_dir, self.last_engine, settings)
                result = f"Generated Slurm job script:\n{path}"
            if self.last_engine == "ORCA" and settings["orca_mapspc_enabled"]:
                result += "\nGenerated run_orca_mapspc.sh in each ORCA calculation folder; submit_slurm.sh runs it automatically after ORCA succeeds."
            self.status.setText(result + "\n\nMove the calculation folder to the cluster, then run bash submit_all_slurm.sh for a pathway batch or sbatch submit_slurm.sh for a single calculation.")
            QMessageBox.information(self, "Slurm scripts generated", self.status.text())
        except Exception as exc:
            QMessageBox.warning(self, "Slurm script generation", str(exc))
