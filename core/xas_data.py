"""Readers for plain-text XAS spectra produced by FDMNES and ORCA utilities."""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np


def read_numeric_spectrum(path: str | Path) -> np.ndarray:
    """Read a whitespace/comma separated numeric table, ignoring text headers.

    FDMNES and ORCA output files may contain descriptive header lines. The
    first numeric column is interpreted as energy and the second as total
    absorption intensity by the XAS analysis panel.
    """
    path = Path(path)
    rows: list[list[float]] = []
    width = None
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith(("#", "!", "%", ";")):
                continue
            tokens = re.split(r"[\s,;]+", stripped)
            values = []
            for token in tokens:
                try:
                    value = float(token.replace("D", "E").replace("d", "e"))
                except ValueError:
                    values = []
                    break
                if not math.isfinite(value):
                    values = []
                    break
                values.append(value)
            if len(values) < 2:
                continue
            if width is None:
                width = len(values)
            if len(values) >= width:
                rows.append(values[:width])
    if len(rows) < 2:
        raise ValueError(f"No usable two-column numeric spectrum found in {path.name}")
    return np.asarray(rows, dtype=float)


def load_xas_xy(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Return energy and total-intensity columns, sorted by energy."""
    data = read_numeric_spectrum(path)
    x, y = data[:, 0], data[:, 1]
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) < 2:
        raise ValueError(f"Not enough valid points in {Path(path).name}")
    order = np.argsort(x)
    return x[order], y[order]
