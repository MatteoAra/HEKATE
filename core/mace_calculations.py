"""Optional MACE-backed ASE relaxation and climbing-image NEB engines.

MACE is imported only when a calculation is requested. The GUI can therefore
run without the optional mace-torch package installed.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np


def _make_calculator(model_path: str | Path, device: str = "cpu", dtype: str = "float64"):
    model_path = Path(model_path).expanduser()
    if not model_path.is_file():
        raise FileNotFoundError(f"MACE model file not found: {model_path}")
    try:
        from mace.calculators import MACECalculator
    except ImportError as exc:
        raise ImportError(
            "MACE is not installed. Install PyTorch and mace-torch in this environment; "
            "see the MACE installation instructions for a compatible build."
        ) from exc
    return MACECalculator(model_paths=str(model_path), device=device, default_dtype=dtype)



def copy_interpolation_image(images: Iterable, image_index: int):
    """Return a defensive copy of exactly the requested pathway image.

    The helper deliberately does not infer an endpoint or select an image by
    energy; the GUI's current interpolation index is the sole selector.
    """
    images = list(images)
    if not images:
        raise ValueError("No interpolation images are available.")
    try:
        index = int(image_index)
    except (TypeError, ValueError) as exc:
        raise ValueError("The selected interpolation image index is invalid.") from exc
    if index < 0 or index >= len(images):
        raise IndexError(
            f"Interpolation image index {index} is outside the available range 0–{len(images) - 1}."
        )
    image = images[index]
    if image is None or len(image) == 0:
        raise ValueError(f"Interpolation image {index + 1} is empty.")
    return image.copy()

def relax_structure(atoms, model_path: str | Path, *, device: str = "cpu",
                    dtype: str = "float64", fmax: float = 0.05,
                    steps: int = 500, optimizer: str = "BFGS") -> dict:
    """Relax a copy of an ASE Atoms object; the input is never modified."""
    from ase.optimize import BFGS, FIRE
    if atoms is None or len(atoms) == 0:
        raise ValueError("A non-empty ASE structure is required for relaxation.")
    if fmax <= 0 or steps < 1:
        raise ValueError("fmax must be positive and steps must be at least one.")
    result = atoms.copy()
    result.calc = _make_calculator(model_path, device, dtype)
    initial_energy = float(result.get_potential_energy())
    opt_class = FIRE if optimizer.upper() == "FIRE" else BFGS
    opt = opt_class(result, logfile=None)
    converged = bool(opt.run(fmax=float(fmax), steps=int(steps)))
    final_energy = float(result.get_potential_energy())
    max_force = float(np.linalg.norm(result.get_forces(), axis=1).max())
    return {
        "atoms": result,
        "initial_energy": initial_energy,
        "final_energy": final_energy,
        "max_force": max_force,
        "converged": converged,
        "steps": int(opt.nsteps),
    }


def run_climbing_image_neb(images: Iterable, model_path: str | Path, *,
                           device: str = "cpu", dtype: str = "float64",
                           fmax: float = 0.05, steps: int = 500,
                           spring: float = 0.1, interpolation: str = "idpp") -> dict:
    """Optimise a supplied pathway using ASE climbing-image NEB and MACE.

    Endpoints remain fixed. The highest-energy image is returned as a TS
    candidate; it should be refined/validated before being reported as a
    converged first-order saddle point.
    """
    from ase.mep import NEB
    from ase.optimize import BFGS
    images = [image.copy() for image in images]
    if len(images) < 3:
        raise ValueError("CI-NEB requires at least one intermediate image (3 total minimum).")
    if any(len(image) != len(images[0]) for image in images):
        raise ValueError("All NEB images must contain the same number of atoms.")
    symbols = images[0].get_chemical_symbols()
    pbc = images[0].pbc.copy()
    cell = images[0].cell.array.copy()
    for i, image in enumerate(images):
        if image.get_chemical_symbols() != symbols:
            raise ValueError(f"NEB image {i} has a different atom ordering/composition.")
        if not np.array_equal(image.pbc, pbc) or not np.allclose(image.cell.array, cell, atol=1e-6, rtol=0):
            raise ValueError(f"NEB image {i} has incompatible periodic boundary conditions or cell.")
    for image in images:
        image.calc = _make_calculator(model_path, device, dtype)
    neb = NEB(images, k=float(spring), climb=True)
    neb.interpolate(method=interpolation)
    optimizer = BFGS(neb, logfile=None)
    converged = bool(optimizer.run(fmax=float(fmax), steps=int(steps)))
    energies = [float(image.get_potential_energy()) for image in images]
    ts_index = int(np.argmax(energies))
    return {
        "images": images,
        "energies": energies,
        "ts_index": ts_index,
        "ts_candidate": images[ts_index].copy(),
        "barrier_forward": float(max(energies) - energies[0]),
        "barrier_reverse": float(max(energies) - energies[-1]),
        "converged": converged,
        "steps": int(optimizer.nsteps),
    }
