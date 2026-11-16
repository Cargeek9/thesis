"""Individual model across incumbent ages 0 to L - 1, under both end-of-horizon options.

For each incumbent (older car P61, fleet-average gasoline P60, diesel P77, Honda City
hybrid P25) and age in 2026, the Kim et al. (2003) dynamic program chooses when to
replace it and with what (China-built Dolphin or new hybrid; every later purchase also
free). Reported: first replacement year and car, and the saving against the keep
baseline (keep to age L, then like-for-like new cars).

Main Thai grid, China reference, alpha = 0.5 (P69 has no point estimate), L = 20 (P66).
End-of-horizon: (a) SPREAD to 2037, (b) FULL_LIFE to T + L - 1. Results depend on the
hybrid's fuel economy, so all three P58 gap cases are in the CSV; the figure shows face
value.

Run: uv run python scripts/individual_by_age.py
"""

from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

import _figs as G
from thesis import individual as I
from thesis.scenarios import DEFAULT_SERVICE_LIFE, REAL_WORLD_GAP, EndOfHorizon, incumbent_age_sweep

INCUMBENTS = ("older_car", "fleet_average", "diesel_car", "honda_city")
INC_LABEL = {"older_car": "Older car, 10 km/L (P61)", "fleet_average": "Fleet-average gasoline (P60)",
             "diesel_car": "Diesel (P77)", "honda_city": "Honda City hybrid (P25)"}
INC_COLOR = dict(zip(INCUMBENTS, G.SLOTS[:4]))
CHOICES = ("ev_cn", "hybrid")
ALPHA = 0.5
EOH_LABEL = {EndOfHorizon.SPREAD: "(a) horizon 2037, production spread",
             EndOfHorizon.FULL_LIFE: "(b) extended to T + L - 1"}


def compute() -> pd.DataFrame:
    rows = []
    for eoh in EndOfHorizon:
        for gap in REAL_WORLD_GAP:
            for inc in INCUMBENTS:
                for age in incumbent_age_sweep(DEFAULT_SERVICE_LIFE):
                    s = I.Setup(incumbent=inc, alpha=ALPHA, incumbent_age=age, gap_case=gap, end_of_horizon=eoh)
                    opt = I.optimal_plan(s, choices=CHOICES)
                    keep = I.emissions(s, "ev_cn", None)
                    first = opt.plan[0] if opt.plan else (None, None)
                    rows.append({
                        "end_of_horizon": eoh.value, "gap_case": gap, "incumbent": inc, "age_2026": age,
                        "retires": s.incumbent_retirement,
                        "first_replacement": first[0], "first_car": first[1],
                        "replaced_before_retirement": first[0] is not None and first[0] < s.incumbent_retirement,
                        "in_near_term_2026_2030": opt.in_near_term,
                        "saving_vs_keep_t": (keep - opt.total) / 1e6,
                        "plan": "; ".join(f"{y} {k}" for y, k in opt.plan),
                    })
    return pd.DataFrame(rows)


def plot(df: pd.DataFrame):
    G.setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    d = df[df.gap_case == "face_value"]
    for r, eoh in enumerate(EndOfHorizon):
        ax_y, ax_s = axes[r]
        for n, inc in enumerate(INCUMBENTS):
            sub = d[(d.end_of_horizon == eoh.value) & (d.incumbent == inc)]
            c = INC_COLOR[inc]
            off = (n - 1.5) * 0.22  # small vertical offset so coincident years stay visible
            ax_y.plot(sub.age_2026, sub.first_replacement + off, color=c, lw=1.5, alpha=0.6)
            for car, mk, face in (("ev_cn", "o", c), ("hybrid", "s", G.SURFACE)):
                p = sub[sub.first_car == car]
                ax_y.plot(p.age_2026, p.first_replacement + off, mk, color=c, mfc=face, mew=1.5, ms=5, ls="none")
            ax_s.plot(sub.age_2026, sub.saving_vs_keep_t, color=c, label=INC_LABEL[inc])
        ret = d[(d.end_of_horizon == eoh.value) & (d.incumbent == INCUMBENTS[0])]
        ax_y.plot(ret.age_2026, ret.retires, color=G.MUTED, lw=1, ls="-", zorder=0)
        ax_y.text(ret.age_2026.iloc[2], ret.retires.iloc[2] + 0.6, "incumbent retires (age L)", fontsize=7, color=G.TEXT_2)
        ax_s.axhline(0, color=G.MUTED, lw=1)
        ax_y.set_ylabel("First replacement year")
        ax_y.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax_y.text(0.99, 0.97, "no marker: kept past the horizon end", transform=ax_y.transAxes,
                  ha="right", va="top", fontsize=7, color=G.TEXT_2)
        ax_s.set_ylabel("Saving vs keep (t CO2e)")
        ax_y.set_title(f"{EOH_LABEL[eoh]}: when to replace", loc="left", fontsize=10)
        ax_s.set_title(f"{EOH_LABEL[eoh]}: saving", loc="left", fontsize=10)
    for ax in axes[1]:
        ax.set_xlabel("Incumbent age in 2026 (completed years)")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0, 1].legend(loc="upper right")
    axes[0, 0].legend(handles=[
        Line2D([], [], marker="o", ls="none", color=G.TEXT_2, label="first car: EV (China-built)"),
        Line2D([], [], marker="s", ls="none", color=G.TEXT_2, mfc=G.SURFACE, label="first car: new hybrid")],
        loc="center right")
    fig.suptitle("Individual replacement by incumbent age (main grid, alpha = 0.5, face value, L = 20)",
                 x=0.01, ha="left", fontsize=11, color=G.TEXT)
    fig.text(0.01, -0.02, "Keep baseline: incumbent to age L, then a new car of the same powertrain "
             "(diesel successor uses P77 fleet-average fuel use, a placeholder, which drives the diesel V-shape). "
             "Markers offset slightly in y.", fontsize=7.5, color=G.TEXT_2)
    fig.tight_layout()
    return fig


def main() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = compute()
    for eoh in EndOfHorizon:
        print(f"\n{EOH_LABEL[eoh]}")
        for gap in REAL_WORLD_GAP:
            print(f"  gap case {gap}")
            for inc in INCUMBENTS:
                sub = df[(df.end_of_horizon == eoh.value) & (df.gap_case == gap) & (df.incumbent == inc)]
                now = sub[sub.first_replacement == 2026]
                early = sub[sub.replaced_before_retirement]
                a10 = sub[sub.age_2026 == 10].iloc[0]
                print(f"    {inc:14s} replace in 2026 at ages {_ranges(now.age_2026)}; "
                      f"before retirement at ages {_ranges(early.age_2026)}; "
                      f"age 10: {a10.plan or 'keep'} (saving {a10.saving_vs_keep_t:.1f} t)")
    G.save(plot(df), "individual_by_age", df)


def _ranges(ages) -> str:
    ages = sorted(int(a) for a in ages)
    if not ages:
        return "none"
    out, start, prev = [], ages[0], ages[0]
    for a in ages[1:] + [None]:
        if a is None or a != prev + 1:
            out.append(f"{start}" if start == prev else f"{start}-{prev}")
            if a is not None:
                start = a
        if a is not None:
            prev = a
    return ", ".join(out)


if __name__ == "__main__":
    main()
