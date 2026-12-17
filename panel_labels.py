"""Bold panel letters (a, b, c, ...) for multi-panel matplotlib figures."""

from __future__ import annotations

from string import ascii_lowercase
from typing import Iterable

from matplotlib.axes import Axes


def label_panels(axes: Iterable[Axes], fontsize: float = 13) -> None:
    """Put a bold letter just outside the top-left corner of each panel, in order.

    Pass the panels in reading order (row by row), and only the ones in use:
    hidden spare panels in a grid should be left out.
    """
    for letter, ax in zip(ascii_lowercase, axes):
        ax.text(-0.02, 1.02, letter, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=fontsize, fontweight="bold")
