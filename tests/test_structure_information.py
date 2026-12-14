from types import SimpleNamespace

from core.structures import get_structure_information


class FakeAtoms:
    def __init__(self, pbc, volume=10.0):
        self.pbc = SimpleNamespace(tolist=lambda: list(pbc))
        self.cell = SimpleNamespace(tolist=lambda: [[0.0, 0.0, 0.0]] * 3)
        self._volume = volume
        self.volume_called = False

    def get_chemical_formula(self):
        return "CuO4"

    def get_chemical_symbols(self):
        return ["Cu", "O", "O", "O", "O"]

    def __len__(self):
        return 5

    def get_volume(self):
        self.volume_called = True
        return self._volume


def test_nonperiodic_cluster_does_not_request_volume():
    atoms = FakeAtoms((False, False, False))
    info = get_structure_information(atoms)
    assert info["volume"] is None
    assert atoms.volume_called is False


def test_partially_periodic_structure_has_no_3d_volume():
    atoms = FakeAtoms((True, True, False))
    info = get_structure_information(atoms)
    assert info["volume"] is None
    assert atoms.volume_called is False


def test_fully_periodic_structure_keeps_volume():
    atoms = FakeAtoms((True, True, True), volume=123.456)
    info = get_structure_information(atoms)
    assert info["volume"] == 123.456
    assert atoms.volume_called is True
