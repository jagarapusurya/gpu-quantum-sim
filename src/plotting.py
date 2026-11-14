"""Shared matplotlib style so every figure looks consistent."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless-safe backend
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"cpu": "#4C72B0", "gpu": "#76B900", "fci": "#222222", "hf": "#C44E52", "vqe": "#DD8452"}


def set_style() -> None:
    """Apply a clean, publication-style rcParams preset."""
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 11, "axes.titlesize": 13, "axes.labelsize": 12,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.3, "legend.frameon": False,
        "lines.linewidth": 2.0, "lines.markersize": 6,
    })
