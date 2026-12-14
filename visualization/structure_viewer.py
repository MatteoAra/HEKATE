
import numpy as np
import pyvista as pv
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QLabel)
from PyQt6.QtCore import pyqtSignal
from pyvistaqt import QtInteractor
from ase.data import covalent_radii
from visualization.element_colours import get_element_colour
from visualization.bonding import detect_bonds


class StructureViewer(QWidget):
    atom_selected = pyqtSignal(dict)
    
    def __init__(self, parent=None):

        super().__init__(parent)

        self.atoms = None
        self.selected_atom = None
        self.atom_positions = None

        self.plotter = None

        self.setup_ui()

    # -------------------------------------------------
    # GUI setup
    # -------------------------------------------------

    def setup_ui(self):

        layout = QVBoxLayout(self)

        layout.setContentsMargins(0, 0, 0, 0)

        self.plotter = QtInteractor(self)

        layout.addWidget(self.plotter.interactor)

        self.selection_label = QLabel(
            "Select an atom to display its information."
        )

        layout.addWidget(self.selection_label)

        self.plotter.set_background("#151C27")

        self.plotter.add_axes()

        self.plotter.enable_trackball_style()

    # -------------------------------------------------
    # Clear viewer
    # -------------------------------------------------

    def clear(self):

        # Disable previous picking before clearing.
        self.plotter.disable_picking()
        self.atoms = None
        self.selected_atom = None
        self.atom_positions = None
        self.selection_label.setText("No structure loaded.")
        self.plotter.clear()
        self.plotter.set_background("#151C27")
        self.plotter.add_axes()
        self.plotter.render()
        self.selection_label.setText("Select an atom to display its information.")
        self.atom_selected.emit({})

    # -------------------------------------------------
    # Load structure
    # -------------------------------------------------

    def set_structure(self, atoms):

        if atoms is None:
            self.clear()
            return

        # Important: disable picking from previous structure.
        self.plotter.disable_picking()

        self.atoms = atoms.copy()

        self.atom_positions = self.atoms.get_positions()

        self.selected_atom = None

        self.selection_label.setText(
            "Select an atom to display its information."
        )

        self.plotter.clear()

        self.plotter.set_background("#151C27")

        self.plotter.add_axes()

        self.draw_bonds()

        self.draw_atoms()

        self.draw_unit_cell()

        self.plotter.reset_camera()

        self.plotter.render()

        # Enable picking exactly once for this structure.
        # Point picking passes a world-space coordinate to the callback.
        # Mesh picking passes a mesh object, which cannot be treated as xyz.
        self.plotter.enable_point_picking(
            callback=self.on_atom_picked,
            show_message=False,
            show_point=False,
            left_clicking=True
        )
    
    # -------------------------------------------------
    # Draw atoms
    # -------------------------------------------------

    def draw_atoms(self):

        if self.atoms is None:
            return

        positions = self.atom_positions

        symbols = self.atoms.get_chemical_symbols()

        for element in sorted(set(symbols)):

            indices = [
                i for i, symbol in enumerate(symbols)
                if symbol == element
            ]

            element_positions = positions[indices]

            # Create point cloud.
            point_cloud = pv.PolyData(element_positions)

            atomic_number = self.atoms[indices[0]].number

            radius = max(
                0.25,
                float(covalent_radii[atomic_number]) * 0.45
            )

            sphere = pv.Sphere(
                radius=radius,
                theta_resolution=24,
                phi_resolution=24
            )

            # Glyph each atom without requiring orientation data.
            spheres = point_cloud.glyph(geom=sphere, scale=False, orient=False)
            self.plotter.add_mesh(spheres, color=get_element_colour(element), smooth_shading=True, specular=0.3, specular_power=20, name=f"atoms_{element}", pickable=True)

    # -------------------------------------------------
    # Draw bonds
    # -------------------------------------------------

    def draw_bonds(self):

        if self.atoms is None:
            return

        bonds = detect_bonds(self.atoms)

        if not bonds:
            return

        points = []

        lines = []

        for bond in bonds:

            _, _, position_i, position_j = bond

            start = len(points)

            points.append(position_i)

            points.append(position_j)

            lines.extend([2, start, start + 1])

        bond_mesh = pv.PolyData()

        bond_mesh.points = np.asarray(points)

        bond_mesh.lines = np.asarray(
            lines,
            dtype=np.int64
        )

        self.plotter.add_mesh(
            bond_mesh,
            color="#AAB4C3",
            line_width=3,
            name="bonds"
        )

    # -------------------------------------------------
    # Draw periodic unit cell
    # -------------------------------------------------

    def draw_unit_cell(self):

        if self.atoms is None:
            return

        cell = np.asarray(self.atoms.cell)

        pbc = np.asarray(self.atoms.pbc, dtype=bool)

        active_axes = np.flatnonzero(pbc)

        if len(active_axes) == 0:
            return

        if np.linalg.norm(cell[active_axes]) < 1e-10:
            return

        points = []

        for mask in range(2 ** len(active_axes)):

            corner = np.zeros(3)

            for bit, axis in enumerate(active_axes):

                if mask & (1 << bit):
                    corner += cell[axis]

            points.append(corner)

        lines = []

        for mask in range(2 ** len(active_axes)):

            for bit in range(len(active_axes)):

                if mask & (1 << bit):
                    continue

                other = mask | (1 << bit)

                lines.extend([2, mask, other])

        cell_mesh = pv.PolyData()

        cell_mesh.points = np.asarray(points)

        cell_mesh.lines = np.asarray(
            lines,
            dtype=np.int64
        )

        self.plotter.add_mesh(
            cell_mesh,
            color="#718096",
            line_width=2,
            name="unit_cell"
        )

    # -------------------------------------------------
    # Atom selection
    # -------------------------------------------------

    def on_atom_picked(self, point, actor=None):

        if self.atoms is None or point is None:
            return

        point = np.asarray(point, dtype=float)

        if point.shape != (3,) or not np.all(np.isfinite(point)):
            return

        # The picker reports a point on the atom surface; resolve it to
        # the nearest atomic centre.
        distances = np.linalg.norm(
            self.atom_positions - point.reshape(1, 3),
            axis=1
        )

        index = int(np.argmin(distances))

        self.selected_atom = index

        atom = self.atoms[index]

        position = atom.position

        information = {
            "index": index + 1,
            "element": atom.symbol,
            "atomic_number": atom.number,
            "x": float(position[0]),
            "y": float(position[1]),
            "z": float(position[2]),
            "periodic": bool(np.any(self.atoms.pbc))
        }

        self.selection_label.setText(
            f"Atom {index + 1} | {atom.symbol} | "
            f"X: {position[0]:.3f} Å | "
            f"Y: {position[1]:.3f} Å | "
            f"Z: {position[2]:.3f} Å"
        )

        self.highlight_atom(index)

        self.atom_selected.emit(information)

    # -------------------------------------------------
    # Highlight selected atom
    # -------------------------------------------------

    def highlight_atom(self, index):
        self.plotter.remove_actor("selected_atom", reset_camera=False)
        position = self.atom_positions[index]
        sphere = pv.Sphere(radius=0.7, center=position, theta_resolution=24, phi_resolution=24)
        self.plotter.add_mesh(sphere, color="#FACC15", style="wireframe", line_width=3, name="selected_atom")
        self.plotter.render()

    # -------------------------------------------------
    # Get selected atom information
    # -------------------------------------------------

    def get_selected_atom_information(self):
        if self.selected_atom is None:
            return None

        index = self.selected_atom
        atom = self.atoms[index]

        return {
            "index": index + 1,
            "element": atom.symbol,
            "atomic_number": atom.number,
            "x": float(atom.position[0]),
            "y": float(atom.position[1]),
            "z": float(atom.position[2]),
            "periodic": bool(np.any(self.atoms.pbc))
        }

    # -------------------------------------------------
    # Cleanup
    # -------------------------------------------------

    def closeEvent(self, event):
        if self.plotter is not None:
            self.plotter.disable_picking()
            self.plotter.close()
        super().closeEvent(event)
