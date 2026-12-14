import numpy as np
import pytest
from ase import Atoms
from ase.geometry import find_mic

from core.atom_matching import match_atoms
from core.structural_alignment import align_structures, kabsch_align


def _rotate_translate(positions):
    angle = np.deg2rad(37.0)
    rotation = np.array([
        [np.cos(angle), -np.sin(angle), 0.0],
        [np.sin(angle),  np.cos(angle), 0.0],
        [0.0,            0.0,           1.0],
    ])
    translation = np.array([4.2, -2.3, 1.7])
    return positions @ rotation + translation


def test_matches_reordered_atoms_and_aligns_rigid_body():
    symbols = ["C", "H", "H", "O", "N"]
    positions = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 3.0],
        [2.5, 1.0, 1.2],
    ])
    initial = Atoms(symbols, positions=positions)

    # final atom order is [O, H(2), C, N, H(1)]
    permutation = [3, 2, 0, 4, 1]
    final_positions = _rotate_translate(positions[permutation])
    final = Atoms([symbols[i] for i in permutation], positions=final_positions)

    result = match_atoms(initial, final)

    assert sorted(result.initial_to_final) == list(range(len(initial)))
    assert [final[i].symbol for i in result.initial_to_final] == symbols
    np.testing.assert_allclose(
        result.aligned_final.get_positions(), positions, atol=1e-7
    )
    assert result.rmsd == pytest.approx(0.0, abs=1e-7)


def test_mapping_inverse_is_consistent():
    initial = Atoms("COH", positions=[[0, 0, 0], [1, 0, 0], [0, 2, 0]])
    final = initial[[2, 0, 1]]
    result = match_atoms(initial, final)
    for initial_index, final_index in enumerate(result.initial_to_final):
        assert result.final_to_initial[final_index] == initial_index


def test_rejects_different_composition():
    initial = Atoms("CO", positions=[[0, 0, 0], [1, 0, 0]])
    final = Atoms("CH", positions=[[0, 0, 0], [1, 0, 0]])
    with pytest.raises(ValueError, match="same chemical composition"):
        match_atoms(initial, final)


def test_periodic_matching_requires_same_cell():
    initial = Atoms("H", positions=[[0, 0, 0]], cell=[5, 5, 5], pbc=True)
    final = Atoms("H", positions=[[0, 0, 0]], cell=[6, 5, 5], pbc=True)
    with pytest.raises(ValueError, match="identical unit cells"):
        match_atoms(initial, final)


def test_periodic_matching_preserves_cell_frame_and_returns_no_rmsd():
    initial = Atoms(
        "HHO", positions=[[0.2, 0, 0], [2.0, 0, 0], [0.0, 3.0, 0]],
        cell=[10, 10, 10], pbc=True
    )
    final = Atoms(
        "HHO", positions=[[2.0, 0, 0], [0.2, 0, 0], [0.0, 3.0, 0]],
        cell=[10, 10, 10], pbc=True
    )
    result = match_atoms(initial, final)
    assert result.periodic is True
    assert result.rmsd is None
    np.testing.assert_allclose(
        result.aligned_final.get_positions(), initial.get_positions()
    )


def test_kabsch_aligns_known_rigid_transform():
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]], dtype=float)
    moving = _rotate_translate(reference)
    result = kabsch_align(reference, moving)
    np.testing.assert_allclose(result.positions, reference, atol=1e-8)
    assert result.rmsd == pytest.approx(0.0, abs=1e-8)


def test_alignment_rejects_periodic_structures():
    reference = Atoms("H", positions=[[0, 0, 0]], cell=[5, 5, 5], pbc=True)
    moving = reference.copy()
    with pytest.raises(ValueError, match="disabled for periodic"):
        align_structures(reference, moving, [0])


def test_periodic_symmetric_slab_keeps_stationary_atoms_and_matches_movers():
    """A periodic metal slab must not arbitrarily permute equivalent metal sites."""
    # Twenty-seven stationary Pd sites on a regular 3x3x3 fractional grid.
    pd_positions = np.array([
        [x, y, z]
        for z in (0.0, 3.0, 6.0)
        for y in (0.0, 3.0, 6.0)
        for x in (0.0, 3.0, 6.0)
    ])
    initial_positions = np.vstack([
        pd_positions,
        [4.8, 6.2, 7.1],  # C
        [5.1, 4.7, 7.2],  # O
    ])
    final_positions = initial_positions.copy()
    final_positions[27] = [3.5, 6.4, 8.3]
    final_positions[28] = [3.7, 6.5, 10.0]

    symbols = ["Pd"] * 27 + ["C", "O"]
    initial = Atoms(symbols, positions=initial_positions, cell=[12, 12, 12], pbc=True)
    final = Atoms(symbols, positions=final_positions, cell=[12, 12, 12], pbc=True)

    result = match_atoms(initial, final)
    assert result.initial_to_final == tuple(range(29))

    displacement = initial.positions - result.aligned_final.positions
    displacement, _ = find_mic(displacement, cell=initial.cell, pbc=initial.pbc)
    distances = np.linalg.norm(displacement, axis=1)
    np.testing.assert_allclose(distances[:27], 0.0, atol=1e-10)
    assert np.all(distances[27:] > 0.1)
