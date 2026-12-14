"""XAS results discovery, ORCA mapspc processing and spectrum plotting."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PyQt6.QtCore import QProcess
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QGroupBox, QLabel,
    QPushButton, QLineEdit, QFileDialog, QListWidget, QListWidgetItem,
    QDoubleSpinBox, QSpinBox, QComboBox, QTextEdit, QMessageBox, QSplitter
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from core.xas_data import load_xas_xy


@dataclass
class SpectrumFile:
    path: Path
    engine: str
    label: str



class XASAnalysisPanel(QWidget):
    """Browse calculation folders, process ORCA outputs and compare spectra."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.main_window = parent
        self.root_folder: Path | None = None
        self.spectra: list[SpectrumFile] = []
        self.orca_outputs: list[Path] = []
        self.process: QProcess | None = None
        self._mapspc_queue: list[Path] = []
        self._build_ui()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(12)
        title = QLabel("XAS Analysis")
        title.setObjectName("title")
        root.addWidget(title)
        intro = QLabel(
            "Load a calculations folder to discover FDMNES convoluted spectra and ORCA mapspc spectra. "
            "Select one or more results to overlay them in the plot. ORCA output files can be processed here."
        )
        intro.setWordWrap(True)
        intro.setObjectName("subtitle")
        root.addWidget(intro)

        folder_row = QHBoxLayout()
        self.folder_edit = QLineEdit()
        self.folder_edit.setReadOnly(True)
        self.folder_edit.setPlaceholderText("Select a calculations folder…")
        browse = QPushButton("Browse…")
        browse.clicked.connect(self.browse_folder)
        scan = QPushButton("Scan folder")
        scan.clicked.connect(self.scan_folder)
        folder_row.addWidget(self.folder_edit, 1)
        folder_row.addWidget(browse)
        folder_row.addWidget(scan)
        root.addLayout(folder_row)

        split = QSplitter()
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)

        results_group = QGroupBox("Discovered spectra")
        results_layout = QVBoxLayout(results_group)
        self.spectrum_list = QListWidget()
        self.spectrum_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.spectrum_list.itemDoubleClicked.connect(lambda _item: self.plot_selected())
        results_layout.addWidget(self.spectrum_list)
        result_buttons = QHBoxLayout()
        select_all = QPushButton("Select all")
        select_all.clicked.connect(self.spectrum_list.selectAll)
        clear = QPushButton("Clear selection")
        clear.clicked.connect(self.spectrum_list.clearSelection)
        plot = QPushButton("Plot selected")
        plot.clicked.connect(self.plot_selected)
        result_buttons.addWidget(select_all)
        result_buttons.addWidget(clear)
        result_buttons.addWidget(plot)
        results_layout.addLayout(result_buttons)
        left_layout.addWidget(results_group, 1)

        orca_group = QGroupBox("ORCA spectrum processing (orca_mapspc)")
        oform = QFormLayout(orca_group)
        self.mapspc_path = QLineEdit()
        self.mapspc_path.setPlaceholderText("Path to orca_mapspc executable")
        map_browse = QPushButton("Browse…")
        map_browse.clicked.connect(self.browse_mapspc)
        map_row = QHBoxLayout()
        map_row.addWidget(self.mapspc_path, 1)
        map_row.addWidget(map_browse)
        map_wrap = QWidget(); map_wrap.setLayout(map_row)
        oform.addRow("orca_mapspc executable", map_wrap)
        self.spectrum_type = QComboBox()
        self.spectrum_type.addItems(["ABSQ", "ABS", "XASQ", "XAS", "XASSOC", "SOCABSQ"])
        oform.addRow("Spectrum type", self.spectrum_type)
        self.energy_min = QDoubleSpinBox(); self.energy_min.setRange(-100000, 100000); self.energy_min.setDecimals(2); self.energy_min.setValue(7000)
        self.energy_max = QDoubleSpinBox(); self.energy_max.setRange(-100000, 100000); self.energy_max.setDecimals(2); self.energy_max.setValue(17150)
        oform.addRow("Energy minimum (eV)", self.energy_min)
        oform.addRow("Energy maximum (eV)", self.energy_max)
        self.width_spin = QDoubleSpinBox(); self.width_spin.setRange(0.001, 1000); self.width_spin.setDecimals(3); self.width_spin.setValue(1.5)
        oform.addRow("Broadening FWHM (eV)", self.width_spin)
        self.points_spin = QSpinBox(); self.points_spin.setRange(10, 1000000); self.points_spin.setValue(1500)
        oform.addRow("Number of points", self.points_spin)
        self.process_orca_button = QPushButton("Process all ORCA output files")
        self.process_orca_button.clicked.connect(self.process_orca_outputs)
        oform.addRow(self.process_orca_button)
        left_layout.addWidget(orca_group)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        plot_group = QGroupBox("Spectrum plot")
        plot_layout = QVBoxLayout(plot_group)
        self.figure = Figure(figsize=(7, 5), tight_layout=True)
        self.canvas = FigureCanvas(self.figure)
        # Matplotlib's native toolbar supplies Home, Back/Forward, Pan, Zoom,
        # subplot configuration and Save Figure controls.
        self.toolbar = NavigationToolbar(self.canvas, self)
        self.axes = self.figure.add_subplot(111)
        self.axes.set_xlabel("Energy (eV)")
        self.axes.set_ylabel("Intensity (arb. units)")
        self.axes.grid(True, alpha=0.25)
        plot_layout.addWidget(self.toolbar)
        plot_layout.addWidget(self.canvas, 1)
        right_layout.addWidget(plot_group, 1)
        self.log = QTextEdit(); self.log.setReadOnly(True); self.log.setMaximumHeight(125)
        self.log.setPlaceholderText("Processing and discovery messages will appear here.")
        right_layout.addWidget(self.log)

        split.addWidget(left)
        split.addWidget(right)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        root.addWidget(split, 1)

    def browse_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select calculations folder", self.folder_edit.text())
        if folder:
            self.root_folder = Path(folder)
            self.folder_edit.setText(folder)
            self.scan_folder()

    def browse_mapspc(self):
        filename, _ = QFileDialog.getOpenFileName(self, "Select orca_mapspc executable", self.mapspc_path.text().strip())
        if filename:
            self.mapspc_path.setText(filename)

    def scan_folder(self):
        folder_text = self.folder_edit.text().strip()
        if not folder_text:
            QMessageBox.information(self, "Select folder", "Select the root folder containing the calculation folders first.")
            return
        root = Path(folder_text)
        if not root.is_dir():
            QMessageBox.warning(self, "Folder not found", f"The selected folder does not exist:\n{root}")
            return
        self.root_folder = root
        self.spectra = []
        self.orca_outputs = []
        # FDMNES files are explicitly identified by the _conv.txt suffix.
        for path in sorted(root.rglob("*_conv.txt")):
            self.spectra.append(SpectrumFile(path, "FDMNES", f"FDMNES | {path.relative_to(root)}"))
        # ORCA output files are retained for mapspc processing. Prefer all .out
        # files because the generated ORCA input basename can vary by workflow.
        for path in sorted(root.rglob("*.out")):
            if not path.is_file() or path.name.lower().startswith("slurm-"):
                continue
            metadata_path = path.parent / "calculation.json"
            if metadata_path.is_file():
                try:
                    import json
                    if json.loads(metadata_path.read_text(encoding="utf-8")).get("engine", "").upper() != "ORCA":
                        continue
                except (OSError, ValueError):
                    pass
            self.orca_outputs.append(path)
        # Already processed mapspc spectra can be loaded without reprocessing.
        for pattern in ("*.absq.dat", "*.abs.dat", "*.xasq.dat", "*.xas.dat", "*.xassoc.dat", "*.socabsq.dat"):
            for path in sorted(root.rglob(pattern)):
                self.spectra.append(SpectrumFile(path, "ORCA", f"ORCA | {path.relative_to(root)}"))
        self._refresh_spectrum_list()
        self.log.append(
            f"Scanned {root}\nFound {sum(s.engine == 'FDMNES' for s in self.spectra)} FDMNES spectra, "
            f"{sum(s.engine == 'ORCA' for s in self.spectra)} ORCA spectra and {len(self.orca_outputs)} ORCA output files."
        )

    def _refresh_spectrum_list(self):
        self.spectrum_list.clear()
        for spectrum in self.spectra:
            item = QListWidgetItem(spectrum.label)
            item.setData(256, str(spectrum.path))
            item.setToolTip(str(spectrum.path))
            self.spectrum_list.addItem(item)

    def process_orca_outputs(self):
        if self.process is not None and self.process.state() != QProcess.ProcessState.NotRunning:
            QMessageBox.warning(self, "Processing in progress", "An orca_mapspc process is already running.")
            return
        executable = self.mapspc_path.text().strip()
        if not executable:
            # The ORCA utilities normally sit beside the ORCA executable.
            calculations = getattr(self.main_window, "calculations_page", None)
            orca_executable = calculations.orca_executable.text().strip() if calculations else ""
            if orca_executable:
                from pathlib import Path
                base = Path(orca_executable)
                candidates = [base.parent / ("orca_mapspc.exe" if base.suffix.lower() == ".exe" else "orca_mapspc"),
                              base.parent / "orca_mapspc.exe", base.parent / "orca_mapspc"]
                match = next((candidate for candidate in candidates if candidate.is_file()), None)
                if match:
                    executable = str(match)
                    self.mapspc_path.setText(executable)
        if not executable:
            QMessageBox.warning(self, "orca_mapspc required", "Specify the path to the orca_mapspc executable. It is normally located beside the ORCA executable.")
            return
        if not self.orca_outputs:
            QMessageBox.information(self, "No ORCA outputs", "No .out files were found. Scan the selected folder first.")
            return
        if self.energy_max.value() <= self.energy_min.value():
            QMessageBox.warning(self, "Invalid energy range", "The maximum energy must be greater than the minimum energy.")
            return
        self._mapspc_queue = list(self.orca_outputs)
        self.process_orca_button.setEnabled(False)
        self.log.append(f"Starting orca_mapspc for {len(self._mapspc_queue)} ORCA output file(s).")
        self._run_next_mapspc()

    def _run_next_mapspc(self):
        if not self._mapspc_queue:
            self.process_orca_button.setEnabled(True)
            self.process = None
            self.log.append("ORCA spectrum processing finished. Rescanning for generated .dat spectra.")
            self.scan_folder()
            return
        output = self._mapspc_queue.pop(0)
        self.process = QProcess(self)
        self.process.setWorkingDirectory(str(output.parent))
        self.process.readyReadStandardOutput.connect(self._read_mapspc_stdout)
        self.process.readyReadStandardError.connect(self._read_mapspc_stderr)
        self.process.finished.connect(lambda code, status, source=output: self._mapspc_finished(source, code))
        args = [
            output.name, self.spectrum_type.currentText(), "-eV",
            f"-x0{self.energy_min.value():g}", f"-x1{self.energy_max.value():g}",
            f"-w{self.width_spin.value():g}", f"-n{self.points_spin.value()}",
        ]
        self.log.append(f"Running orca_mapspc: {output.relative_to(self.root_folder) if self.root_folder else output.name}")
        self.process.start(self.mapspc_path.text().strip(), args)
        if not self.process.waitForStarted(5000):
            self.log.append(f"ERROR: Could not start orca_mapspc: {self.process.errorString()}")
            self.process = None
            self._run_next_mapspc()

    def _read_mapspc_stdout(self):
        if self.process:
            text = bytes(self.process.readAllStandardOutput()).decode(errors="replace").strip()
            if text:
                self.log.append(text[-2000:])

    def _read_mapspc_stderr(self):
        if self.process:
            text = bytes(self.process.readAllStandardError()).decode(errors="replace").strip()
            if text:
                self.log.append(text[-2000:])

    def _mapspc_finished(self, source: Path, exit_code: int):
        if exit_code == 0:
            self.log.append(f"Completed: {source.name}")
        else:
            self.log.append(f"ERROR: orca_mapspc exited with code {exit_code} for {source.name}")
        self._run_next_mapspc()

    def plot_selected(self):
        selected = self.spectrum_list.selectedItems()
        if not selected:
            QMessageBox.information(self, "Select spectra", "Select one or more spectra to plot.")
            return
        self.axes.clear()
        plotted = 0
        failures = []
        for item in selected:
            path = Path(item.data(256))
            spectrum = next((entry for entry in self.spectra if entry.path == path), None)
            engine = spectrum.engine if spectrum else "Unknown"
            try:
                x, y = load_xas_xy(path)
                label = f"{engine}: {path.parent.name}/{path.name}"
                self.axes.plot(x, y, label=label, linewidth=1.5)
                plotted += 1
            except Exception as exc:
                failures.append(f"{path.name}: {exc}")
        self.axes.set_xlabel("Energy (eV)")
        self.axes.set_ylabel("Intensity (arb. units)")
        self.axes.set_title("X-ray absorption spectra")
        self.axes.grid(True, alpha=0.25)
        if plotted:
            self.axes.legend(fontsize="small")
        self.canvas.draw_idle()
        if failures:
            self.log.append("Could not plot:\n" + "\n".join(failures))
        else:
            self.log.append(f"Plotted {plotted} spectrum/spectra.")
