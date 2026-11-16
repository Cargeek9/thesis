"""Shared figure style and output helpers for the thesis figure scripts.

Colors follow a validated categorical palette (fixed slot order, never cycled) on a light
surface. Every car type keeps one color across all figures. Static PNGs for the thesis;
each script also saves the data behind its figure as CSV.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs"

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
MUTED = "#898781"
GRID = "#e4e3df"

# Categorical slots, in order (light mode).
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]

# One color per car type, everywhere.
TYPE_COLOR = {"ev": SLOTS[0], "hybrid": SLOTS[1], "gasoline": SLOTS[2], "diesel": SLOTS[3]}
TYPE_LABEL = {"ev": "EV (Dolphin)", "hybrid": "Hybrid", "gasoline": "Gasoline", "diesel": "Diesel"}

# P58 gap cases as a 3-series categorical (first three slots validate all-pairs).
GAP_COLOR = {"face_value": SLOTS[0], "wltp_era": SLOTS[1], "nedc_analogue": SLOTS[2]}
GAP_LABEL = {"face_value": "Gap 0% (face value)", "wltp_era": "Gap 20%", "nedc_analogue": "Gap 39%"}
GAP_MARKER = {"face_value": "o", "wltp_era": "s", "nedc_analogue": "D"}

GRID_LABEL = {
    "main": "VRE Plus, EGAT targets (main)",
    "base": "Base",
    "vre_plus": "VRE Plus",
    "vre_plus_bess": "VRE Plus + BESS",
}

# Diverging: blue (negative = lower) <-> neutral gray <-> red (positive = higher).
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#184f95", "#6da7ec", "#f0efec", "#f09291", "#b2302f"]
)


def setup_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_2,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": TEXT_2,
        "ytick.labelcolor": TEXT_2,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "legend.labelcolor": TEXT_2,
        "lines.linewidth": 2,
        "lines.markersize": 6,
        "font.size": 9,
    })


def save(fig, name: str, df=None, index: bool = False) -> Path:
    """Save outputs/<name>.png (and outputs/<name>.csv if df is given)."""
    OUT.mkdir(exist_ok=True)
    png = OUT / f"{name}.png"
    fig.savefig(png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    if df is not None:
        df.to_csv(OUT / f"{name}.csv", index=index)
    print(f"\nSaved {png}" + (f" and {name}.csv" if df is not None else ""))
    return png


def mt(grams: float) -> float:
    """grams -> Mt CO2e."""
    return grams / 1e12
