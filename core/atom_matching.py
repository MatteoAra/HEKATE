"""Chemical-identity-constrained atom matching for ASE structures."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from ase import Atoms
from ase.geometry import find_mic
from scipy.optimize import linear_sum_assignment

from core.structural_alignment import align_structures


@dataclass(frozen=True)
class AtomMapping:
    """Correspondence from initial atom indices to final atom indices.

    ``initial_to_final[i]`` is the final-structure atom corresponding to
    initial-structure atom ``i``. ``aligned_final`` is reordered into initial
    atom order. For non-periodic structures it is also rigid-body aligned.
    Periodic structures retain their cell coordinate frame and are only
    reordered; ``rmsd`` is then None because a rigid-body RMSD would be
    misleading without a separate periodic translation/alignment convention.
    """

    initial_to_final: Tuple[int, ...]
    aligned_final: Atoms
    rmsd: Optional[float]
    iterations: int
    periodic: bool

    @property
    def final_to_initial(self) -> Tuple[int, ...]:
        inverse = [0] * len(self.initial_to_final)
        for initial_index, final_index in enumerate(self.initial_to_final):
            inverse[final_index] = initial_index
        return tuple(inverse)


def _validate_structures(initial: Atoms, final: Atoms, cell_tolerance: float):
    if not isinstance(initial, Atoms) or not isinstance(final, Atoms):
        raise TypeError("initial and final must both be ASE Atoms objects.")
    if len(initial) != len(final):
        raise ValueError("Initial and final structures must contain the same number of atoms.")

    initial_symbols = initial.get_chemical_symbols()
    final_symbols = final.get_chemical_symbols()
    if Counter(initial_symbols) != Counter(final_symbols):
        raise ValueError(
            "Initial and final structures must have the same chemical composition."
        )

    initial_pbc = np.asarray(initial.pbc, dtype=bool)
    final_pbc = np.asarray(final.pbc, dtype=bool)
    if not np.array_equal(initial_pbc, final_pbc):
        raise ValueError(
            "Initial and final structures must have identical periodic boundary-condition flags."
        )

    periodic = bool(np.any(initial_pbc))
    if periodic and not np.allclose(
        np.asarray(initial.cell), np.asarray(final.cell),
        rtol=0.0, atol=cell_tolerance
    ):
        raise ValueError(
            "Periodic atom matching currently requires identical unit cells."
        )

    for label, atoms in (("initial", initial), ("final", final)):
        positions = np.asarray(atoms.get_positions(), dtype=float)
        if not np.all(np.isfinite(positions)):
            raise ValueError(f"{label.capitalize()} coordinates must all be finite.")

    return initial_symbols, final_symbols, periodic


def _distance_matrix(atoms: Atoms) -> np.ndarray:
    positions = np.asarray(atoms.get_positions(), dtype=float)
    vectors = positions[None, :, :] - positions[:, None, :]
    if np.any(atoms.pbc):
        vectors, _ = find_mic(
            vectors.reshape(-1, 3), cell=atoms.cell, pbc=atoms.pbc
        )
        vectors = vectors.reshape(len(atoms), len(atoms), 3)
    return np.linalg.norm(vectors, axis=2)


def _environment_descriptors(distance_matrix, symbols):
    """Build rotation/translation-invariant, element-resolved distance features."""
    groups = {
        element: np.asarray(
            [i for i, symbol in enumerate(symbols) if symbol == element],
            dtype=int,
        )
        for element in sorted(set(symbols))
    }

    descriptors = []
    for atom_index, atom_symbol in enumerate(symbols):
        parts = []
        for element, indices in groups.items():
            selected = indices
            if element == atom_symbol:
                selected = indices[indices != atom_index]
            parts.append(np.sort(distance_matrix[atom_index, selected]))
        descriptors.append(
            np.concatenate(parts) if parts else np.empty(0, dtype=float)
        )
    return descriptors


def _element_constrained_assignment(cost, initial_symbols, final_symbols):
    mapping = np.full(len(initial_symbols), -1, dtype=int)
    for element in sorted(set(initial_symbols)):
        initial_indices = np.asarray(
            [i for i, symbol in enumerate(initial_symbols) if symbol == element],
            dtype=int,
        )
        final_indices = np.asarray(
            [i for i, symbol in enumerate(final_symbols) if symbol == element],
            dtype=int,
        )
        rows, columns = linear_sum_assignment(cost[np.ix_(initial_indices, final_indices)])
        mapping[initial_indices[rows]] = final_indices[columns]
    if np.any(mapping < 0):
        raise RuntimeError("Atom matching did not assign every atom.")
    return mapping


def _periodic_displacement_assignment(initial, final, initial_symbols, final_symbols):
    """Match periodic atoms by minimum-image displacement in the shared cell.

    Periodic crystals commonly contain symmetry-equivalent sites. Their local
    distance fingerprints can be identical, so fingerprint matching may
    arbitrarily permute atoms that have not moved. The shared cell provides a
    common coordinate frame; minimum-image cross-structure distances preserve
    stationary sites and pair each element to its nearest final counterpart.
    """
    initial_positions = np.asarray(initial.get_positions(), dtype=float)
    final_positions = np.asarray(final.get_positions(), dtype=float)
    vectors = final_positions[None, :, :] - initial_positions[:, None, :]
    vectors, _ = find_mic(
        vectors.reshape(-1, 3), cell=initial.cell, pbc=initial.pbc
    )
    distances = np.linalg.norm(vectors.reshape(len(initial), len(final), 3), axis=2)

    cost = np.full((len(initial), len(final)), np.inf, dtype=float)
    for i, symbol_i in enumerate(initial_symbols):
        for j, symbol_j in enumerate(final_symbols):
            if symbol_i == symbol_j:
                cost[i, j] = distances[i, j]
    return _element_constrained_assignment(cost, initial_symbols, final_symbols)


def _descriptor_assignment(initial, final, initial_symbols, final_symbols):
    initial_distances = _distance_matrix(initial)
    final_distances = _distance_matrix(final)
    initial_features = _environment_descriptors(initial_distances, initial_symbols)
    final_features = _environment_descriptors(final_distances, final_symbols)

    cost = np.zeros((len(initial), len(final)), dtype=float)
    for i, symbol_i in enumerate(initial_symbols):
        for j, symbol_j in enumerate(final_symbols):
            if symbol_i != symbol_j:
                cost[i, j] = np.inf
            else:
                delta = initial_features[i] - final_features[j]
                cost[i, j] = float(np.linalg.norm(delta))
    return _element_constrained_assignment(cost, initial_symbols, final_symbols)


def match_atoms(
    initial: Atoms,
    final: Atoms,
    *,
    refine: bool = True,
    max_iterations: int = 20,
    cell_tolerance: float = 1.0e-6,
) -> AtomMapping:
    """Match atoms by element and local distance-environment fingerprints.

    Non-periodic structures are initially matched using sorted,
    element-resolved interatomic-distance fingerprints, followed by iterative
    Kabsch/assignment refinement. Periodic structures are matched by
    element-constrained minimum-image cross-structure distances in their shared
    unit-cell frame. This preserves stationary atoms in symmetric crystals.

    Atom counts and chemical composition must agree. Periodic structures must
    have matching PBC flags and identical cells; they are reordered but not
    rigidly rotated/aligned.

    This is an automatic geometric correspondence, not a chemical reaction
    graph matcher. Symmetry-equivalent atoms can have multiple equally valid
    mappings. For highly rearranged systems, inspect the mapping before using
    it to construct a reaction pathway.
    """
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):
        raise TypeError("max_iterations must be a positive integer.")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1.")
    if not np.isfinite(cell_tolerance) or cell_tolerance < 0:
        raise ValueError("cell_tolerance must be a finite non-negative number.")

    initial_symbols, final_symbols, periodic = _validate_structures(
        initial, final, cell_tolerance
    )
    if periodic:
        # In a periodic system both endpoints share the same unit-cell frame.
        # Direct minimum-image assignment avoids arbitrary permutations among
        # symmetry-equivalent lattice sites in environment fingerprints.
        mapping = _periodic_displacement_assignment(
            initial, final, initial_symbols, final_symbols
        )
    else:
        mapping = _descriptor_assignment(
            initial, final, initial_symbols, final_symbols
        )

    iterations = 0
    if refine and not periodic and len(initial) > 1:
        reference_positions = np.asarray(initial.get_positions(), dtype=float)
        final_positions = np.asarray(final.get_positions(), dtype=float)

        for iteration in range(max_iterations):
            reordered = final_positions[mapping]
            # Local import avoids duplicating the Kabsch implementation.
            from core.structural_alignment import kabsch_align
            alignment = kabsch_align(reference_positions, reordered)
            aligned_positions = final_positions @ alignment.rotation + alignment.translation

            cost = np.full((len(initial), len(final)), np.inf, dtype=float)
            for i, element_i in enumerate(initial_symbols):
                for j, element_j in enumerate(final_symbols):
                    if element_i == element_j:
                        cost[i, j] = np.linalg.norm(
                            reference_positions[i] - aligned_positions[j]
                        )

            updated = _element_constrained_assignment(
                cost, initial_symbols, final_symbols
            )
            iterations = iteration + 1
            if np.array_equal(updated, mapping):
                break
            mapping = updated

    if periodic:
        aligned_final = final[list(mapping)].copy()
        rmsd = None
    else:
        aligned_final, alignment = align_structures(initial, final, mapping)
        rmsd = alignment.rmsd

    return AtomMapping(
        initial_to_final=tuple(int(i) for i in mapping),
        aligned_final=aligned_final,
        rmsd=rmsd,
        iterations=iterations,
        periodic=periodic,
    )
