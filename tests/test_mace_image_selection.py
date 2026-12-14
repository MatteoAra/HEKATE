import pytest

from core.mace_calculations import copy_interpolation_image


class DummyImage:
    def __init__(self, marker):
        self.marker = marker

    def __len__(self):
        return 1

    def copy(self):
        return DummyImage(self.marker)


def test_relaxation_input_is_a_copy_of_exact_selected_interpolation_image():
    images = [DummyImage("initial"), DummyImage("middle-1"), DummyImage("middle-2"), DummyImage("final")]
    selected = copy_interpolation_image(images, 2)
    assert selected.marker == "middle-2"
    assert selected is not images[2]


def test_interpolation_image_selection_rejects_invalid_index():
    images = [DummyImage("initial"), DummyImage("final")]
    with pytest.raises(IndexError, match="outside the available range"):
        copy_interpolation_image(images, 2)


def test_interpolation_image_selection_rejects_empty_pathway():
    with pytest.raises(ValueError, match="No interpolation images"):
        copy_interpolation_image([], 0)
