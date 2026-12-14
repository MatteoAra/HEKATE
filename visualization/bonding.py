
import numpy as np

from ase.data import covalent_radii
from ase.neighborlist import neighbor_list


def detect_bonds(atoms, bond_multiplier=1.15):
    """
    Detect bonds using covalent radii.

    Periodic image shifts are retained so that bonds crossing
    periodic boundaries can also be represented.

    Parameters
    ----------
    atoms : ase.Atoms
        Atomic structure.

    bond_multiplier : float
        Multiplier applied to the sum of covalent radii.

    Returns
    -------
    list
        List of tuples containing:

        (atom_index_1, atom_index_2, position_1, position_2)
    """

    if len(atoms) < 2:
        return []

    atomic_numbers = atoms.get_atomic_numbers()

    cutoffs = (
        covalent_radii[atomic_numbers] * bond_multiplier
    )

    indices_i, indices_j, shifts = neighbor_list(
        "ijS",
        atoms,
        cutoffs,
        self_interaction=False
    )

    positions = atoms.get_positions()
    cell = np.asarray(atoms.cell)

    bonds = []
    seen = set()

    for i, j, shift in zip(indices_i, indices_j, shifts):

        shift = np.asarray(shift, dtype=int)

        # Avoid duplicate representations of the same bond.
        if i < j:
            key = (int(i), int(j), tuple(shift))
        else:
            key = (int(j), int(i), tuple(-shift))

        if key in seen:
            continue

        seen.add(key)

        position_i = positions[i]

        position_j = positions[j] + shift @ cell

        bonds.append(
            (
                int(i),
                int(j),
                position_i.copy(),
                position_j.copy()
            )
        )

    return bonds
