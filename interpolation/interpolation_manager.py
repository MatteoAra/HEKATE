
"""Central manager for ASE structure interpolation."""

from __future__ import annotations

from typing import List

from ase import Atoms

from .linear import linear_interpolate
from .fractional import fractional_interpolate
from .spline import spline_interpolate


INTERPOLATION_METHODS = {
    "linear": linear_interpolate,
    "fractional": fractional_interpolate,
    "spline": spline_interpolate,
}


def get_available_methods() -> list[str]:
    """Return the available interpolation method identifiers."""
    return list(INTERPOLATION_METHODS.keys())


def interpolate_structures(
    initial: Atoms,
    final: Atoms,
    method: str = "linear",
    n_intermediate: int = 5,
    *,
    mic: bool = True,
    cell_tolerance: float = 1.0e-6,
) -> List[Atoms]:
    """
    Interpolate between initial and final ASE structures.

    Parameters
    ----------
    initial : ase.Atoms
        Initial atomic structure.

    final : ase.Atoms
        Final atomic structure.

    method : str
        Interpolation method:
            "linear"      : Cartesian linear interpolation
            "fractional"  : Fractional-coordinate interpolation
            "spline"      : Cubic spline interpolation

    n_intermediate : int
        Number of intermediate structures.

    mic : bool
        Apply the minimum image convention where applicable.

    cell_tolerance : float
        Absolute tolerance for comparing unit cells.

    Returns
    -------
    list[ase.Atoms]
        Initial structure, intermediate structures and final structure.
    """

    if not isinstance(method, str):
        raise TypeError("Interpolation method must be a string.")

    method = method.lower().strip()

    if method not in INTERPOLATION_METHODS:
        available = ", ".join(INTERPOLATION_METHODS)

        raise ValueError(
            f"Unknown interpolation method '{method}'. "
            f"Available methods: {available}"
        )

    interpolation_function = INTERPOLATION_METHODS[method]

    return interpolation_function(
        initial,
        final,
        n_intermediate=n_intermediate,
        mic=mic,
        cell_tolerance=cell_tolerance,
    )
