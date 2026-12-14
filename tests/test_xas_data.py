from pathlib import Path

import numpy as np
import pytest

from core.xas_data import load_xas_xy, read_numeric_spectrum


def test_reads_fdmnes_style_conv_with_text_header(tmp_path: Path):
    source = tmp_path / "sample_conv.txt"
    source.write_text(
        "FDMNES convoluted spectrum\nEnergy(eV) Mu\n"
        "2.0 0.25\n0.0 0.05\n1.0 0.15\n",
        encoding="utf-8",
    )
    x, y = load_xas_xy(source)
    np.testing.assert_allclose(x, [0.0, 1.0, 2.0])
    np.testing.assert_allclose(y, [0.05, 0.15, 0.25])


def test_reads_orca_mapspc_five_column_data(tmp_path: Path):
    source = tmp_path / "orca.out.absq.dat"
    source.write_text(
        "# energy total x y z\n7000 0.1 0.02 0.03 0.05\n"
        "7001 0.2 0.04 0.06 0.10\n",
        encoding="utf-8",
    )
    data = read_numeric_spectrum(source)
    assert data.shape == (2, 5)
    x, y = load_xas_xy(source)
    np.testing.assert_allclose(x, [7000, 7001])
    np.testing.assert_allclose(y, [0.1, 0.2])


def test_rejects_file_without_numeric_spectrum(tmp_path: Path):
    source = tmp_path / "empty.txt"
    source.write_text("header only\nnot numeric\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_xas_xy(source)
