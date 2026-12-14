
from ase.data import chemical_symbols
from ase.data.colors import jmol_colors


def get_element_colour(element):
    """
    Return the Jmol RGB colour for a chemical element.

    Parameters
    ----------
    element : str
        Chemical element symbol.

    Returns
    -------
    tuple
        RGB colour with values between 0 and 1.
    """

    if element not in chemical_symbols:
        return (0.7, 0.7, 0.7)

    atomic_number = chemical_symbols.index(element)

    if atomic_number == 0:
        return (0.7, 0.7, 0.7)

    colour = jmol_colors[atomic_number]

    return tuple(float(value) for value in colour)
