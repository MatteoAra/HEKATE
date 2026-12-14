"""Rigid-body alignment utilities for ASE atomic structures.

The Kabsch transform is applied to row-vector coordinates:
    aligned = moving @ rotation + translation
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ase import Atoms


@dataclass(frozen=True)
class AlignmentResult:
    """Result of aligning one set of coordinates onto another."""

    positions: np.ndarray
    rotation: np.ndarray
    translation: np.ndarray
    rmsd: float


def kabsch_align(reference_positions, moving_positions) -> AlignmentResult:
    """Rigidly align ``moving_positions`` onto ``reference_positions``.

    Both arrays must have shape (N, 3) and represent already-corresponding
    points. Translation and proper rotation are fitted; reflection is excluded.
    """
    reference = np.asarray(reference_positions, dtype=float)
    moving = np.asarray(moving_positions, dtype=float)

    if reference.ndim != 2 or reference.shape[1:] != (3,):
        raise ValueError("reference_positions must have shape (N, 3).")
    if moving.shape != reference.shape:
        raise ValueError("Moving and reference coordinates must have equal shape.")
    if len(reference) == 0:
        raise ValueError("At least one atom is required for alignment.")
    if not np.all(np.isfinite(reference)) or not np.all(np.isfinite(moving)):
        raise ValueError("Coordinates must all be finite.")

    reference_center = reference.mean(axis=0)
    moving_center = moving.mean(axis=0)
    reference_centered = reference - reference_center
    moving_centered = moving - moving_center

    covariance = moving_centered.T @ reference_centered
    u, _, vt = np.linalg.svd(covariance)

    correction = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        correction[-1, -1] = -1.0

    rotation = u @ correction @ vt
    translation = reference_center - moving_center @ rotation
    aligned = moving @ rotation + translation

    rmsd = float(np.sqrt(np.mean(np.sum((aligned - reference) ** 2, axis=1))))

    return AlignmentResult(
        positions=aligned,
        rotation=rotation,
        translation=translation,
        rmsd=rmsd,
    )


def align_structures(
    reference: Atoms,
    moving: Atoms,
    moving_indices_for_reference,
):
    """Reorder ``moving`` into reference atom order and Kabsch-align it.

    ``moving_indices_for_reference[i]`` gives the index in ``moving`` that
    corresponds to atom ``i`` in ``reference``. Rigid-body alignment is only
    defined here for non-periodic structures; periodic cells establish their
    own reference frame and must not be freely rotated.
    """
    if not isinstance(reference, Atoms) or not isinstance(moving, Atoms):
        raise TypeError("reference and moving must both be ASE Atoms objects.")
    if len(reference) != len(moving):
        raise ValueError("Structures must contain the same number of atoms.")
    if np.any(reference.pbc) or np.any(moving.pbc):
        raise ValueError(
            "Rigid-body Kabsch alignment is disabled for periodic structures; "
            "the unit cell defines the coordinate frame."
        )

    indices = tuple(int(i) for i in moving_indices_for_reference)
    if len(indices) != len(reference) or sorted(indices) != list(range(len(moving))):
        raise ValueError("Atom mapping must be a permutation of all moving atom indices.")

    reordered = moving[list(indices)].copy()
    result = kabsch_align(reference.get_positions(), reordered.get_positions())
    reordered.set_positions(result.positions)
    return reordered, result
