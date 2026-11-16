"""Threshold maps: Thai-built minus China-built Dolphin production emissions over
alpha (P69) x delta_other (P70).

    M_TH(s) - M_CN(s) = M0 * alpha * (g_TH(s) - g_CN(s)) / P16 + delta_other

Use-phase emissions are identical (same car, same Thai grid), so this is also the
difference in lifetime emissions. Negative (blue) = building in Thailand lowers
emissions. The zero contour is the threshold: delta_other* = M0 alpha (g_CN - g_TH)/P16.

Figure: Thai main grid vs China reference, build years 2026, 2030, 2037. CSV: every
Thai scenario x China scenario x build year.

Run: uv run python scripts/threshold_maps.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import _figs as G
from thesis import grids, params
from thesis import vehicles as V
from thesis.scenarios import CHINA_GRID, THAI_GRID

YEARS = (2026, 2030, 2037)


def diff_map(year: int, thai: str, china: str, alpha: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """alpha x delta grid of M_TH - M_CN, grams."""
    a, d = alpha[:, None], delta[None, :]
    return V.production_th(year, a, d, thai) - V.production_cn(year, a, china)


def compute():
    alpha, delta = params.sweep("P69"), params.sweep("P70")
    rows = []
    for thai in THAI_GRID:
        for china in CHINA_GRID:
            for y in YEARS:
                m = diff_map(y, thai, china, alpha, delta)
                for i, a in enumerate(alpha):
                    for j, d in enumerate(delta):
                        rows.append({"thai_grid": thai, "china_grid": china, "build_year": y, "alpha": a,
                                     "delta_other_t": d / 1e6, "M_TH_minus_M_CN_t": m[i, j] / 1e6})
    return alpha, delta, pd.DataFrame(rows)


def plot(alpha, delta):
    G.setup_style()
    fig, axes = plt.subplots(1, len(YEARS), figsize=(11, 3.8), sharey=True)
    lim = max(np.abs(diff_map(y, "main", "reference", alpha, delta)).max() for y in YEARS) / 1e6
    for ax, y in zip(axes, YEARS):
        m = diff_map(y, "main", "reference", alpha, delta) / 1e6
        im = ax.pcolormesh(delta / 1e6, alpha, m, cmap=G.DIVERGING, vmin=-lim, vmax=lim, shading="nearest")
        cs = ax.contour(delta / 1e6, alpha, m, levels=[0], colors=G.TEXT, linewidths=1.5)
        ax.clabel(cs, fmt={0: "break-even"}, fontsize=7)
        g_th = grids.intensity("Thailand", "main", y)
        g_cn = grids.intensity("China", "reference", y)
        ax.set_title(f"Built {y}", loc="left")
        ax.text(0.02, 0.02, f"Thai grid {g_th:.0f} vs China {g_cn:.0f} g/kWh", transform=ax.transAxes,
                fontsize=7, color=G.TEXT, bbox=dict(fc=G.SURFACE, ec="none", alpha=0.85, pad=2))
        ax.set_xlabel("delta_other (t CO2e), P70")
        ax.grid(False)
    axes[0].set_ylabel("alpha, electricity share of production (P69)")
    cb = fig.colorbar(im, ax=axes, shrink=0.9, pad=0.015)
    cb.set_label("Thai-built minus China-built (t CO2e)\nblue: Thai-built lower", color=G.TEXT_2)
    cb.outline.set_visible(False)
    fig.suptitle("Localization threshold maps: Thai main grid (P54) vs China reference (IEA STEPS)",
                 x=0.01, ha="left", fontsize=11, color=G.TEXT)
    return fig


def main() -> None:
    alpha, delta, df = compute()
    m0 = V.m0_icct() / 1e6
    print(f"M0 = {m0:.3f} t. Break-even delta_other* (t CO2e) = M0 alpha (g_CN - g_TH) / P16")
    print(f"{'thai':14s} {'china':13s} " + "  ".join(f"{y}: a=0.5   a=1.0" for y in YEARS))
    for thai in THAI_GRID:
        for china in CHINA_GRID:
            cells = []
            for y in YEARS:
                gap = (grids.intensity("China", china, y) - grids.intensity("Thailand", thai, y)) / grids.anchor("China")
                cells.append(f"{m0 * 0.5 * gap:+6.2f}  {m0 * gap:+6.2f}")
            print(f"{thai:14s} {china:13s} " + "    ".join(cells))
    print("Positive delta_other* = Thai build may cost up to that much extra in non-grid emissions "
          "and still break even.")
    G.save(plot(alpha, delta), "threshold_maps", df)


if __name__ == "__main__":
    main()
