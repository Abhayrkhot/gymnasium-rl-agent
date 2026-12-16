"""Plot colours and helpers shared by the grid-world figures."""

from __future__ import annotations

import numpy as np

# Categorical slots 1-3 of a CVD-validated palette (all-pairs safe for <= 3 series).
SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT, TEXT_2, GRID, REF = "#191919", "#666666", "#e5e5e5", "#8a8a8a"


def _rolling(values: list[float], window: int) -> np.ndarray:
    """Moving average over the last ``window`` values (fewer at the start)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return arr
    csum = np.cumsum(np.insert(arr, 0, 0.0))
    out = np.empty_like(arr)
    for i in range(arr.size):
        lo = max(0, i + 1 - window)
        out[i] = (csum[i + 1] - csum[lo]) / (i + 1 - lo)
    return out


def _style(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2)
