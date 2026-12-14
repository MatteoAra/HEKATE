
"""ASE-based cubic spline interpolation."""

from __future__ import annotations

from typing import List

import numpy as np
from ase import Atoms
from ase.geometry import find_mic
from scipy.interpolate import CubicSpline


def spline_interpolate(
    initial: Atoms,
    final: Atoms,
    n_intermediate: int = 5,
    *,
    mic: bool = True,
    cell_tolerance: float = 1.0e-6,
) -> List[Atoms]:
    """
    Cubic spline interpolation of Cartesian atomic coordinates.

    Uses a natural cubic spline independently for each Cartesian
    coordinate.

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

    # Define spline endpoints.
    path_coordinates = np.array([0.0, 1.0])

    # Construct a natural cubic spline for each atomic coordinate.
    spline = CubicSpline(
        path_coordinates,
        np.stack([start, start + displacement]),
        axis=0,
        bc_type="natural",
    )

    fractions = np.linspace(
        0.0,
        1.0,
        n_intermediate + 2,
    )

    images = []

    for fraction in fractions:
        positions = spline(fraction)

        image = initial.copy()
        image.set_positions(positions)

        images.append(image)

    # Preserve the supplied endpoints exactly.
    images[0] = initial.copy()
    images[-1] = final.copy()

    return images
