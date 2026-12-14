
"""ASE-based Cartesian linear interpolation."""

from __future__ import annotations

from typing import List

import numpy as np
from ase import Atoms
from ase.geometry import find_mic


def linear_interpolate(
    initial: Atoms,
    final: Atoms,
    n_intermediate: int = 5,
    *,
    mic: bool = True,
    cell_tolerance: float = 1.0e-6,
) -> List[Atoms]:
    """
    Cartesian linear interpolation between two structures.

    Returns:
        [initial, intermediate images..., final]
    """

    if not isinstance(initial, Atoms) or not isinstance(final, Atoms):
        raise TypeError("initial and final must be ASE Atoms objects.")

    if isinstance(n_intermediate, bool) or not isinstance(
        n_intermediate, (int, np.integer)
    ):
        raise TypeError("n_intermediate must be a non-negative integer.")

    if n_intermediate < 0:
        raise ValueError("n_intermediate cannot be negative.")

    if len(initial) != len(final):
        raise ValueError("Structures must contain the same number of atoms.")

    if initial.get_chemical_symbols() != final.get_chemical_symbols():
        raise ValueError("Atomic species and ordering must be identical.")

    if not np.array_equal(initial.pbc, final.pbc):
        raise ValueError("PBC flags must be identical.")

    periodic = bool(np.any(initial.pbc))

    if periodic and not np.allclose(
        initial.cell,
        final.cell,
        rtol=0.0,
        atol=cell_tolerance,
    ):
        raise ValueError("Periodic structures must have identical cells.")

    start = np.asarray(initial.get_positions(), dtype=float)
    end = np.asarray(final.get_positions(), dtype=float)

    if not np.all(np.isfinite(start)) or not np.all(np.isfinite(end)):
        raise ValueError("Atomic coordinates must be finite.")

    displacement = end - start

    if periodic and mic:
        displacement, _ = find_mic(
            displacement,
            cell=initial.cell,
            pbc=initial.pbc,
        )

    denominator = n_intermediate + 1
    images = []

    for i in range(denominator + 1):
        fraction = i / denominator

        image = initial.copy()
        image.set_positions(start + fraction * displacement)

        images.append(image)

    # Preserve the exact supplied final structure.
    images[-1] = final.copy()

    return images
