"""Sensitivities: the L = 20 survival case (P73), the accounting window (default 2080 vs
ends 2050 and 2055, P81: the truncation effect), and the 16- vs 20-year vehicle life (P66).

Fleet planner (survival and window): fixed small-car fleet, starting fleet by fuel,
decision years 2026-2037. Reported: planner's first EV year and saving against keeping the
2025 registration mix, on the policy-relevant 2026-2050 total (comparable across cases:
same years, the planner's choices differ) and on each case's own window.
Per-car life: the per-car Lambda and crossover use the survival curve by default
(P71/P72); fixed 16- and 20-year lives (P66) are sensitivities, reported on the per-car
crossover year vs a new hybrid.

alpha = 0.5 (no point estimate); every Thai grid; all three P58 gap cases in the CSV, face
value in the figure.

Run: uv run python scripts/sensitivities.py
"""

from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import _figs as G
from planner_mix import baseline_mix
from thesis import aggregate as A
from thesis.scenarios import REAL_WORLD_GAP, SERVICE_LIFE, THAI_GRID, WINDOW_END

ALPHA = 0.5
FLEET_CASES = {
    "Base: fitted survival, window 2080": dict(),
    "Survival L = 20 (P73)": dict(survival="short_life"),
    "Window ends 2055": dict(window_end=WINDOW_END["2055"]),
    "Window ends 2050": dict(window_end=WINDOW_END["2050"]),
}
LIFE_CASES = {
    "survival (default)": dict(),
    **{f"fixed {L} yr (P66)": dict(per_car_basis="fixed", service_life=L) for L in sorted(SERVICE_LIFE.values())},
}
LIFE_STYLE = dict(zip(LIFE_CASES, (("o", True), ("o", False), ("s", False))))
GRID_MARKER = {"main": "o", "base": "s", "vre_plus": "D", "vre_plus_bess": "^"}
GRID_COLOR = dict(zip(THAI_GRID, G.SLOTS[:4]))


def compute():
    bm = baseline_mix()
    fleet, life = [], []
    for case, kw in FLEET_CASES.items():
        for thai in THAI_GRID:
            for gap in REAL_WORLD_GAP:
                s = A.AggSetup(alpha=ALPHA, thai_scenario=thai, gap_case=gap, **kw)
                opt, bl = A.fleet_plan(s), A.fleet_plan(s, mix=bm)
                ret = opt.retirements
                fleet.append({"case": case, "thai_grid": thai, "gap_case": gap,
                              "first_ev_year": opt.first_ev_year,
                              "choices": ", ".join(f"{y}:{opt.mix.loc[y].idxmax()}" for y in opt.mix.index),
                              "window": f"{opt.window[0]}-{opt.window[1]}",
                              "saving_window_Mt": G.mt(bl.total - opt.total),
                              "saving_window_pct": (bl.total - opt.total) / bl.total,
                              "optimal_2026_2050_Mt": G.mt(opt.reporting_total),
                              "baseline_2026_2050_Mt": G.mt(bl.reporting_total),
                              "saving_2026_2050_Mt": G.mt(bl.reporting_total - opt.reporting_total),
                              "saving_2026_2050_pct": (bl.reporting_total - opt.reporting_total) / bl.reporting_total,
                              "retirements_2026": ret.loc[2026, "retirements"],
                              "retirements_2037": ret.loc[2037, "retirements"]})
    for basis, kw in LIFE_CASES.items():
        for thai in THAI_GRID:
            for gap in REAL_WORLD_GAP:
                s = A.AggSetup(alpha=ALPHA, thai_scenario=thai, gap_case=gap, **kw)
                c = A.crossover(s)
                life.append({"per_car_life": basis, "thai_grid": thai, "gap_case": gap,
                             "crossover_vs_hybrid": c.year, "at_or_before_2026": c.at_start})
    return pd.DataFrame(fleet), pd.DataFrame(life)


def plot(fleet: pd.DataFrame, life: pd.DataFrame):
    G.setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.4, 1]})
    f = fleet[fleet.gap_case == "face_value"]
    cases = list(FLEET_CASES)
    for thai in THAI_GRID:
        sub = f[f.thai_grid == thai].set_index("case").loc[cases]
        ax1.plot(100 * sub["saving_2026_2050_pct"], range(len(cases)), GRID_MARKER[thai], color=GRID_COLOR[thai],
                 mec=G.SURFACE, mew=1.2, ms=8, ls="none", label=G.GRID_LABEL[thai])
    ax1.set_yticks(range(len(cases)))
    ax1.set_yticklabels(cases)
    ax1.invert_yaxis()
    ax1.set_xlabel("Planner saving vs the 2025 registration mix, 2026-2050 (% of baseline)")
    ax1.set_title("Fleet planner: survival and window", loc="left")
    ax1.grid(axis="y", visible=False)
    ax1.legend(loc="upper left", bbox_to_anchor=(0, -0.18), ncol=2)

    l = life[life.gap_case == "face_value"]
    none_x = 2038.5
    cases = list(LIFE_CASES)
    for i, thai in enumerate(THAI_GRID):
        sub = l[l.thai_grid == thai].set_index("per_car_life")["crossover_vs_hybrid"]
        xs = [none_x if pd.isna(sub[c]) else sub[c] for c in cases]
        ax2.plot([min(xs), max(xs)], [i, i], color=G.GRID, lw=2, zorder=0)
        for j, (c, x) in enumerate(zip(cases, xs)):
            mk, filled = LIFE_STYLE[c]
            ax2.plot(x, i + (j - 1) * 0.18, mk, color=GRID_COLOR[thai], mfc=GRID_COLOR[thai] if filled else G.SURFACE,
                     mew=1.5, ms=7, label=c if i == 0 else None)
    ax2.set_yticks(range(len(THAI_GRID)))
    ax2.set_yticklabels([G.GRID_LABEL[t] for t in THAI_GRID])
    ax2.invert_yaxis()
    ax2.set_xticks([2026, 2029, 2032, 2035, none_x])
    ax2.set_xticklabels(["2026", "2029", "2032", "2035", "none\nby 2037"])
    ax2.axvline(2037.75, color=G.MUTED, lw=1)
    ax2.set_xlabel("Per-car crossover year, EV vs new hybrid")
    ax2.set_title("Per-car life: survival vs fixed 16/20 yr", loc="left")
    ax2.grid(axis="y", visible=False)
    ax2.set_xlim(2025.3, none_x + 0.7)
    leg = ax2.legend(loc="upper left", bbox_to_anchor=(0, -0.3), ncol=1)
    for h in leg.legend_handles:
        h.set_color(G.TEXT_2)
    fig.suptitle("Sensitivities (alpha = 0.5, face value)", x=0.01, ha="left", fontsize=11, color=G.TEXT)
    fig.tight_layout()
    return fig


def main() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fleet, life = compute()
    print("Fleet planner, alpha = 0.5: first EV year | saving vs 2025 mix on 2026-2050 and on the "
          "case's own window (Mt, %) | retirements 2026, 2037")
    for case in FLEET_CASES:
        print(f"  {case}")
        for gap in REAL_WORLD_GAP:
            for thai in THAI_GRID:
                r = fleet[(fleet.case == case) & (fleet.thai_grid == thai) & (fleet.gap_case == gap)].iloc[0]
                fe = "none" if pd.isna(r.first_ev_year) else int(r.first_ev_year)
                print(f"    {gap:14s} {thai:14s} first EV {fe!s:5s} 2026-2050: {r.saving_2026_2050_Mt:6.1f} Mt "
                      f"({r.saving_2026_2050_pct:5.1%})  {r.window}: {r.saving_window_Mt:6.1f} Mt "
                      f"({r.saving_window_pct:5.1%})  retire {r.retirements_2026:,.0f} / {r.retirements_2037:,.0f}")
    print("\nPer-car crossover vs hybrid: survival-weighted (default) vs fixed lives (P66), alpha = 0.5")
    for gap in REAL_WORLD_GAP:
        for thai in THAI_GRID:
            v = life[(life.thai_grid == thai) & (life.gap_case == gap)].set_index("per_car_life")["crossover_vs_hybrid"]
            print(f"  {gap:14s} {thai:14s} " + "  ".join(
                f"{c.split(' (')[0]}: {'none' if pd.isna(v[c]) else int(v[c])}" for c in LIFE_CASES))
    G.save(plot(fleet, life), "sensitivities", fleet)
    life.to_csv(G.OUT / "sensitivities_per_car_life.csv", index=False)
    print(f"Also saved {G.OUT / 'sensitivities_per_car_life.csv'}")


if __name__ == "__main__":
    main()
