"""Per-car crossover year: first purchase year in which a new EV (China-built Dolphin) has
lower expected lifetime emissions (survival-weighted Lambda, P71/P72, max age P80) than a
new hybrid, and than a new gasoline eco car, under
each Thai grid scenario and all three P58 gap cases.

alpha (P69) has no point estimate: the CSV covers alpha = 0, 0.5 and 1 (the figure shows
alpha = 0.5 with the 0-1 range as a bar). Fixed 16/20-year lives (P66) are in
scripts/sensitivities.py. "None" = no
crossover by 2037. A crossover in 2026 means the EV is already lower in the first year
searched (crossover at or before 2026).

Run: uv run python scripts/crossover_by_grid.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import _figs as G
from thesis import aggregate as A
from thesis.scenarios import REAL_WORLD_GAP, T0, T_END, THAI_GRID

ALPHAS = (0.0, 0.5, 1.0)
AGAINST = ("hybrid", "gasoline")


def compute() -> pd.DataFrame:
    rows = []
    for thai in THAI_GRID:
        for gap in REAL_WORLD_GAP:
            for alpha in ALPHAS:
                s = A.AggSetup(alpha=alpha, thai_scenario=thai, gap_case=gap)
                for k in AGAINST:
                    c = A.crossover(s, against=k)
                    rows.append({"thai_grid": thai, "gap_case": gap, "alpha": alpha, "against": k,
                                 "crossover_year": c.year, "at_or_before_2026": c.at_start})
    return pd.DataFrame(rows)


def plot(df: pd.DataFrame):
    G.setup_style()
    none_x = T_END + 1.5  # "no crossover by 2037" column
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    grids = list(THAI_GRID)
    for ax, k in zip(axes, AGAINST):
        for gi, thai in enumerate(grids):
            for j, gap in enumerate(REAL_WORLD_GAP):
                y = gi + (j - 1) * 0.22
                sub = df[(df.thai_grid == thai) & (df.gap_case == gap) & (df.against == k)].set_index("alpha")
                yrs = sub["crossover_year"].map(lambda v: none_x if pd.isna(v) else v)
                lo, hi, mid = yrs.min(), yrs.max(), yrs.loc[0.5]
                ax.plot([lo, hi], [y, y], color=G.GAP_COLOR[gap], lw=2, alpha=0.45, solid_capstyle="round")
                ax.plot(mid, y, G.GAP_MARKER[gap], color=G.GAP_COLOR[gap], mec=G.SURFACE, mew=1.5,
                        label=G.GAP_LABEL[gap] if gi == 0 else None)
        ax.axvline(T_END + 0.75, color=G.MUTED, lw=1)
        ax.set_xticks(list(range(T0, T_END + 1, 2)) + [none_x])
        ax.set_xticklabels([str(t) for t in range(T0, T_END + 1, 2)] + ["none\nby 2037"])
        ax.set_xlim(T0 - 0.7, none_x + 0.7)
        ax.set_title(f"EV vs new {G.TYPE_LABEL[k].lower()}", loc="left")
        ax.set_xlabel("First purchase year with lower EV lifetime emissions")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(grids)))
    axes[0].set_yticklabels([G.GRID_LABEL[g] for g in grids])
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower right", title="Real-world gap (P58)", title_fontsize=8)
    fig.suptitle("Per-car crossover year by Thai grid path (marker: alpha = 0.5; bar: alpha 0 to 1)",
                 x=0.01, ha="left", fontsize=11, color=G.TEXT)
    fig.text(0.01, -0.04, "China-built Dolphin; expected lifetime emissions under the fitted survival curve "
             "(P71/P72). Hybrid = Honda City (P25), "
             "gasoline = eco car (P62).", fontsize=7.5, color=G.TEXT_2)
    fig.tight_layout()
    return fig


def main() -> None:
    df = compute()
    print("Crossover year, EV vs hybrid / EV vs gasoline eco car (alpha = 0 | 0.5 | 1); none = none by 2037")
    for (thai, gap), g in df.groupby(["thai_grid", "gap_case"], sort=False):
        cells = []
        for k in AGAINST:
            v = g[g.against == k].set_index("alpha")["crossover_year"]
            cells.append(f"vs {k}: " + " | ".join("none" if pd.isna(v[a]) else f"{int(v[a])}" for a in ALPHAS))
        print(f"  {thai:14s} {gap:14s} " + "   ".join(cells))
    G.save(plot(df), "crossover_by_grid", df)


if __name__ == "__main__":
    main()
