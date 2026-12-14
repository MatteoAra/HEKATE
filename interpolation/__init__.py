
"""ASE-based structure interpolation package."""

from .linear import linear_interpolate
from .fractional import fractional_interpolate
from .spline import spline_interpolate

from .interpolation_manager import (
    interpolate_structures,
    get_available_methods,
    INTERPOLATION_METHODS,
)

__all__ = [
    "linear_interpolate",
    "fractional_interpolate",
    "spline_interpolate",
    "interpolate_structures",
    "get_available_methods",
    "INTERPOLATION_METHODS",
]
