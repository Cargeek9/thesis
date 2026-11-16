"""Planner's optimal new-car mix by year and total fleet emissions, by Thai grid scenario,
compared with a baseline that keeps the 2025 registration mix (fuel_newreg_2025) every
year.

Fleet model: fixed fleet N (P74), fitted survival (P71, P72), starting fleet by fuel and
age (DLT, diesel excluded), calendar-year accounting. Every cohort's type is chosen
separately on the long window 2026-2080 (P81); 2026-2037 are the headline decision years
shown. From the same simulation the policy-relevant total 2026-2050 is reported. Every total is labeled with its years. Planner choices: gasoline eco car, hybrid, EV (China-built Dolphin).
Baseline: 2025 registration shares with diesel removed and the rest rescaled to 1;
plug-ins (not a new-car choice) are counted as hybrids, matching their placeholder.

alpha (P69) has no point estimate: alpha = 0.5 in the figure; the CSV adds 0 and 1.
Results depend on hybrid/eco-car fuel economy, so all three P58 gap cases are reported.

Run: uv run python scripts/planner_mix.py
"""

from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

import _figs as G
from thesis import aggregate as A
from thesis import dlt_data as D
from thesis.scenarios import DECISION_YEARS, REAL_WORLD_GAP, THAI_GRID

ALPHAS = (0.0, 0.5, 1.0)
# Gap cases are ordinal: a neutral light-to-dark ramp, so they never borrow the car-type hues.
GAP_GRAY = {"face_value": "#c3c2b7", "wltp_era": "#898781", "nedc_analogue": "#52514e"}


def baseline_mix() -> dict[str, float]:
    m = D.fuel_mix(D.fuel_newreg(2025))  # diesel removed, in-scope shares rescaled to 1
    mix = {"gasoline": m["gasoline"], "hybrid": m["hybrid"] + m["phev"], "ev": m["ev"]}
    return {k: float(v) for k, v in mix.items()}


def compute():
    base_mix = baseline_mix()
    mixes, totals = [], []
    for thai in THAI_GRID:
        for gap in REAL_WORLD_GAP:
            for alpha in ALPHAS:
                s = A.AggSetup(alpha=alpha, thai_scenario=thai, gap_case=gap)
                opt = A.fleet_plan(s)
                bl = A.fleet_plan(s, mix=base_mix)
                for y in DECISION_YEARS:
                    row = opt.mix.loc[y]
                    mixes.append({"thai_grid": thai, "gap_case": gap, "alpha": alpha, "year": y,
                                  "choice": row.idxmax(), **{f"share_{k}": row[k] for k in A.TYPES}})
                o50, b50 = opt.reporting_total, bl.reporting_total
                totals.append({"thai_grid": thai, "gap_case": gap, "alpha": alpha,
                               "optimal_2026_2080_Mt": G.mt(opt.total),
                               "baseline_2026_2080_Mt": G.mt(bl.total),
                               "saving_2026_2080_Mt": G.mt(bl.total - opt.total),
                               "saving_2026_2080_pct": (bl.total - opt.total) / bl.total,
                               "optimal_2026_2050_Mt": G.mt(o50), "baseline_2026_2050_Mt": G.mt(b50),
                               "saving_2026_2050_Mt": G.mt(b50 - o50),
                               "saving_2026_2050_pct": (b50 - o50) / b50,
                               "first_ev_year": opt.first_ev_year})
    return pd.DataFrame(mixes), pd.DataFrame(totals), base_mix


def plot(mixes: pd.DataFrame, totals: pd.DataFrame):
    G.setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
    m = mixes[mixes.alpha == 0.5]
    rows = [(t, g) for t in THAI_GRID for g in REAL_WORLD_GAP]
    years = list(DECISION_YEARS)
    for i, (t, g) in enumerate(rows):
        sub = m[(m.thai_grid == t) & (m.gap_case == g)].set_index("year")["choice"]
        for y in years:
            ax1.add_patch(plt.Rectangle((y - 0.5 + 0.04, i - 0.42), 0.92, 0.84,
                                        color=G.TYPE_COLOR[sub[y]], lw=0))
    ax1.set_xlim(years[0] - 0.5, years[-1] + 0.5)
    ax1.set_ylim(len(rows) - 0.5, -0.5)
    ax1.set_yticks(range(len(rows)))
    ax1.set_yticklabels([f"{G.GRID_LABEL[t]} · {G.GAP_LABEL[g].replace('Gap ', 'gap ')}" for t, g in rows], fontsize=7.5)
    ax1.set_xticks(years[::2])
    ax1.grid(False)
    for i in range(3, len(rows), 3):
        ax1.axhline(i - 0.5, color=G.SURFACE, lw=4)
    used = [k for k in A.TYPES if (m["choice"] == k).any()]
    ax1.legend(handles=[Patch(color=G.TYPE_COLOR[k], label=G.TYPE_LABEL[k]) for k in used],
               loc="upper left", bbox_to_anchor=(0, -0.08), ncol=len(used))
    ax1.set_title("Planner's new-car choice by year (alpha = 0.5)", loc="left")

    tt = totals[(totals.alpha == 0.5)]
    for j, g in enumerate(REAL_WORLD_GAP):
        sub = tt[tt.gap_case == g].set_index("thai_grid").loc[list(THAI_GRID)]
        y = np.arange(len(THAI_GRID)) + (j - 1) * 0.25
        ax2.barh(y, sub["saving_2026_2050_Mt"], height=0.23, color=GAP_GRAY[g], label=G.GAP_LABEL[g],
                 edgecolor=G.SURFACE, linewidth=1)
        for yy, v in zip(y, sub["saving_2026_2050_Mt"]):
            ax2.text(v + 0.3, yy, f"{v:.1f}", va="center", fontsize=7, color=G.TEXT_2)
    ax2.set_yticks(range(len(THAI_GRID)))
    ax2.set_yticklabels([G.GRID_LABEL[t] for t in THAI_GRID], fontsize=8)
    ax2.invert_yaxis()
    ax2.grid(axis="y", visible=False)
    ax2.set_xlabel("Mt CO2e saved 2026-2050 (policy-relevant total) vs the 2025 mix")
    ax2.set_title("Planner saving vs 2025 mix, 2026-2050", loc="left")
    ax2.legend(loc="upper left", bbox_to_anchor=(0, -0.16), ncol=3, title="Real-world gap (P58)",
               title_fontsize=8)
    fig.text(0.01, -0.12, "Fixed small-car fleet of 8.66 M (P74, diesel excluded), fitted survival. Choices made "
             "on the 2026-2080 window (P81); savings shown for 2026-2050 from the same simulation. "
             "China-built EV.", fontsize=7.5, color=G.TEXT_2)
    fig.tight_layout()
    return fig


def main() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # P57 floor warning: reported in CLAUDE.md limitations
        mixes, totals, base_mix = compute()
    print("Baseline (2025 registration mix, plug-ins as hybrids): "
          + ", ".join(f"{k} {v:.1%}" for k, v in base_mix.items()))
    print("\nalpha = 0.5: planner's choice by year (made on 2026-2080); emissions in Mt CO2e")
    m5 = mixes[mixes.alpha == 0.5]
    for (t, g), sub in m5.groupby(["thai_grid", "gap_case"], sort=False):
        seq = sub.set_index("year")["choice"]
        runs, prev = [], None
        for y, c in seq.items():
            if c != prev:
                runs.append(f"{c} from {y}")
                prev = c
        tr = totals[(totals.alpha == 0.5) & (totals.thai_grid == t) & (totals.gap_case == g)].iloc[0]
        print(f"  {t:14s} {g:14s} {', '.join(runs):34s} "
              f"2026-2050: optimal {tr.optimal_2026_2050_Mt:6.1f} baseline {tr.baseline_2026_2050_Mt:6.1f} "
              f"saving {tr.saving_2026_2050_Mt:5.1f} ({tr.saving_2026_2050_pct:.1%}) | "
              f"2026-2080: saving {tr.saving_2026_2080_Mt:6.1f} ({tr.saving_2026_2080_pct:.1%})")
    print("\nalpha range: saving 2026-2050 (Mt) at alpha 0 | 0.5 | 1, face value")
    for t in THAI_GRID:
        v = totals[(totals.thai_grid == t) & (totals.gap_case == "face_value")].set_index("alpha")["saving_2026_2050_Mt"]
        print(f"  {t:14s} " + " | ".join(f"{v[a]:.1f}" for a in ALPHAS))
    G.save(plot(mixes, totals), "planner_mix", mixes)
    totals.to_csv(G.OUT / "planner_totals.csv", index=False)
    print(f"Also saved {G.OUT / 'planner_totals.csv'}")


if __name__ == "__main__":
    main()
