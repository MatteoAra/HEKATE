"""ASE-based linear reaction-path interpolation, independent of the GUI."""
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
    Return [initial, intermediate images..., final].

    Atoms are matched by their existing index. The function rejects different
    element orderings rather than guessing an atom correspondence. Periodic
    structures must have identical cells and PBC flags.
    """
    if not isinstance(initial, Atoms) or not isinstance(final, Atoms):
        raise TypeError("initial and final must both be ASE Atoms objects.")
    if isinstance(n_intermediate, bool) or not isinstance(
        n_intermediate, (int, np.integer)
    ):
        raise TypeError("n_intermediate must be a non-negative integer.")
    if n_intermediate < 0:
        raise ValueError("n_intermediate cannot be negative.")
    if len(initial) != len(final):
        raise ValueError(
            "Initial and final structures must contain the same number of atoms."
        )
    if initial.get_chemical_symbols() != final.get_chemical_symbols():
        raise ValueError(
            "Initial and final structures must have identical chemical symbols "
            "in the same atom order. Atom matching is not implemented yet."
        )

    initial_pbc = np.asarray(initial.pbc, dtype=bool)
    final_pbc = np.asarray(final.pbc, dtype=bool)
    if not np.array_equal(initial_pbc, final_pbc):
        raise ValueError(
            "Initial and final structures must have identical periodic "
            "boundary-condition flags."
        )

    periodic = bool(np.any(initial_pbc))
    if periodic and not np.allclose(
        np.asarray(initial.cell), np.asarray(final.cell),
        rtol=0.0, atol=cell_tolerance
    ):
        raise ValueError(
            "Periodic interpolation currently requires identical unit cells. "
            "Variable-cell interpolation is not implemented."
        )

    start = np.asarray(initial.get_positions(), dtype=float)
    end = np.asarray(final.get_positions(), dtype=float)
    if not np.all(np.isfinite(start)) or not np.all(np.isfinite(end)):
        raise ValueError("Atomic coordinates must all be finite.")

    displacement = end - start
    if periodic and mic:
        displacement, _ = find_mic(
            displacement, cell=initial.cell, pbc=initial.pbc
        )

    denominator = n_intermediate + 1
    images = []
    for image_index in range(denominator + 1):
        fraction = image_index / denominator
        image = initial.copy()
        image.set_positions(start + fraction * displacement)
        images.append(image)

    # Preserve the supplied endpoint exactly, including its metadata.
    images[-1] = final.copy()
    return images
