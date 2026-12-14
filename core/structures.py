
from pathlib import Path
from ase.io import read


SUPPORTED_FORMATS = [
    ".xyz",
    ".cif",
    ".extxyz",
    ".vasp",
    ".poscar",
]


def load_structure(filename):

    filename = Path(filename)

    if not filename.exists():
        raise FileNotFoundError(filename)

    if filename.suffix.lower() not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported structure format: {filename.suffix}"
        )

    atoms = read(str(filename), index=0)

    return atoms


def get_structure_information(atoms):
    """Return structure metadata without assuming every structure has a cell.

    A conventional XYZ cluster has no lattice vectors, so its volume is
    undefined.  Likewise, a partially periodic slab/wire does not have a
    meaningful three-dimensional periodic-cell volume for this display.
    Only fully 3D-periodic structures are assigned a cell volume.
    """
    periodic = atoms.pbc.tolist()
    is_fully_periodic = len(periodic) == 3 and all(periodic)

    volume = None
    if is_fully_periodic:
        # Keep the guard here as malformed periodic cells can still have zero
        # volume; report that as unavailable rather than breaking structure
        # loading and display.
        try:
            candidate_volume = float(atoms.get_volume())
            if candidate_volume > 0:
                volume = candidate_volume
        except (ValueError, ZeroDivisionError):
            volume = None

    information = {
        "formula": atoms.get_chemical_formula(),
        "number_of_atoms": len(atoms),
        "elements": sorted(set(atoms.get_chemical_symbols())),
        "cell": atoms.cell.tolist(),
        "periodic": periodic,
        "volume": volume,
    }

    return information
