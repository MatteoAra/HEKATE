import numpy as np
import pytest
from ase import Atoms

from core.interpolation import linear_interpolate


def test_interpolation_includes_endpoints_and_requested_images():
    start = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]])
    end = Atoms("H2", positions=[[2, 0, 0], [3, 0, 0]])
    images = linear_interpolate(start, end, n_intermediate=3, mic=False)
    assert len(images) == 5
    np.testing.assert_allclose(images[0].positions, start.positions)
    np.testing.assert_allclose(images[-1].positions, end.positions)
    np.testing.assert_allclose(images[2].positions, [[1, 0, 0], [2, 0, 0]])


def test_zero_intermediate_images():
    images = linear_interpolate(
        Atoms("H", positions=[[0, 0, 0]]),
        Atoms("H", positions=[[1, 0, 0]]),
        n_intermediate=0, mic=False
    )
    assert len(images) == 2


def test_rejects_different_atom_order():
    with pytest.raises(ValueError, match="same atom order"):
        linear_interpolate(
            Atoms("CO", positions=[[0, 0, 0], [1, 0, 0]]),
            Atoms("OC", positions=[[0, 0, 0], [1, 0, 0]])
        )


def test_rejects_different_atom_counts():
    with pytest.raises(ValueError, match="same number of atoms"):
        linear_interpolate(Atoms("H"), Atoms("H2"))


def test_rejects_different_periodic_cells():
    start = Atoms("H", positions=[[0, 0, 0]], cell=[5, 5, 5], pbc=True)
    end = Atoms("H", positions=[[1, 0, 0]], cell=[6, 5, 5], pbc=True)
    with pytest.raises(ValueError, match="identical unit cells"):
        linear_interpolate(start, end)


def test_minimum_image_periodic_interpolation():
    start = Atoms("H", positions=[[0.1, 0, 0]], cell=[10, 10, 10], pbc=True)
    end = Atoms("H", positions=[[9.9, 0, 0]], cell=[10, 10, 10], pbc=True)
    images = linear_interpolate(start, end, n_intermediate=1, mic=True)
    # The halfway image is at the periodic boundary (x=0 or x=10).
    assert min(images[1].positions[0, 0], 10 - images[1].positions[0, 0]) == pytest.approx(0, abs=1e-8)


def test_rejects_negative_image_count():
    with pytest.raises(ValueError, match="non-negative"):
        linear_interpolate(Atoms("H"), Atoms("H"), n_intermediate=-1)
