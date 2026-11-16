"""Calibrate the logistic survival curve of Thai private cars (DLT รย.1).

Method (thesis.fleet):
  1. Rebuild the fleet's single-age structure year by year from 1989, from year-end
     registered totals (cumulative file; age-snapshot totals for 2020-2025).
       1989: steady state, stock spread over ages in proportion to S(a).
       Later years: survivors = previous stock aged by s(a); new cars = total - survivors.
       If survivors exceed the total, new cars = 0 and survivors are scaled down.
  2. Fit L and beta by least squares on the 14 age-band shares (unspecified excluded) of
     all six DLT snapshots, 2020-2025.
Also reports the direct cohort check (annual survival at ages 1-10 from consecutive
snapshots) and implied removals (new registrations minus stock growth), and an L = 20
short-life sensitivity with the fitted beta.

Writes outputs/survival_fit.json, outputs/survival_fit_table.csv,
outputs/survival_curve.csv, outputs/rebuilt_age_2025.csv, outputs/removals.csv.

Run: uv run python scripts/calibrate_survival.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from thesis import dlt_data as D
from thesis import fleet as F
from thesis import params as P
from thesis.scenarios import SURVIVAL_CASES

OUT = F.OUTPUTS_DIR


def pct(x: float, d: int = 2) -> str:
    return f"{100 * x:.{d}f}%"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    stock = D.stock_for_rebuild()
    cum = D.stock_by_year()
    snap_tot = D.total_by_snapshot()
    observed = F.observed_band_shares()
    years = observed.index.to_list()

    print("=" * 78)
    print("Survival calibration: DLT รย.1 private cars (<= 7 seats)")
    print("=" * 78)
    print(f"Stock series {stock.index.min()}-{stock.index.max()}; age snapshots {years}")
    diff = (snap_tot - cum.loc[snap_tot.index]).loc[lambda d: d != 0]
    for y, d in diff.items():
        print(f"  NOTE {y}: snapshot total {snap_tot[y]:,} differs from cumulative file "
              f"{cum[y]:,} ({d:+,}); the snapshot total is used.")
    print("ASSUMPTION: the 1989 fleet is in steady state (its 1989 total is spread over "
          "ages in proportion to S(a)).")

    # --- Fit ----------------------------------------------------------------------
    fit = F.fit_survival(stock, observed)
    starts = [(20.0, 0.2), (35.0, 0.6), (25.0, 0.3)]
    alt = [F.fit_survival(stock, observed, x0=x0) for x0 in starts]
    spread_L = max(abs(a.L - fit.L) for a in alt)
    sv = F.logistic(fit.L, fit.beta)
    rb = F.rebuild(stock, sv)
    for y in rb.scaled_years:
        prev = stock.loc[y - 1]
        print(f"  NOTE {y}: survivors exceed the registered total "
              f"({stock[y]:,} vs {prev:,} the year before, {stock[y] / prev - 1:+.1%}); "
              "new cars set to 0 and survivors scaled down to the total.")

    print("\nFitted parameters (least squares on 14 band shares x "
          f"{len(years)} snapshots = {fit.n_obs} residuals)")
    print(f"  L    = {fit.L:.3f} years")
    print(f"  beta = {fit.beta:.4f} per year")
    print(f"  RMSE = {fit.rmse * 100:.2f} percentage points; converged = {fit.success}; "
          f"max |dL| over {len(starts)} other starting points = {spread_L:.1e}")
    reg = SURVIVAL_CASES["fitted"]
    L_reg, b_reg = P.get(reg["L"]), P.get(reg["beta"])
    print(f"  Register: {reg['L']} L = {L_reg}, {reg['beta']} beta = {b_reg} "
          f"(differences {fit.L - L_reg:+.3f} yr, {fit.beta - b_reg:+.4f}); "
          f"P74 N = {F.fleet_size():,}")

    S = sv.cumulative
    print("\nCumulative survival S(a):  " + "  ".join(f"{a}: {S[a]:.3f}" for a in (5, 10, 15, 20, 25, 30, 35, 40)))
    print(f"Median life (S = 0.5): {np.interp(0.5, S[::-1], np.arange(len(S))[::-1]):.1f} years; "
          f"expected years registered = {sv.mean_life():.1f}")
    print(f"Rebuilt 2025 mean age: {rb.mean_age(2025):.2f} years")

    # --- Fit table ------------------------------------------------------------------
    pred = F.predicted_band_shares(stock, fit.L, fit.beta, years)
    table = (
        pd.concat({"observed": observed, "predicted": pred}, names=["series"])
        .stack().rename("share").reset_index()
        .rename(columns={"level_2": "band"})
        .pivot_table(index=["year", "band"], columns="series", values="share", sort=False)
        .reset_index()
    )
    table["diff_pp"] = 100 * (table["predicted"] - table["observed"])
    table.to_csv(OUT / "survival_fit_table.csv", index=False)
    worst = table.loc[table["diff_pp"].abs().idxmax()]
    print(f"\nFit table: max |predicted - observed| = {abs(worst.diff_pp):.2f} pp "
          f"({int(worst.year)}, band {worst.band}); mean |diff| = {table.diff_pp.abs().mean():.2f} pp")
    print("Predicted - observed share by band (pp):")
    print(table.pivot(index="year", columns="band", values="diff_pp")[list(D.BAND_LABELS)].round(2).to_string())

    # --- Direct cohort check ----------------------------------------------------------
    w = D.age_bands_wide()
    single = [str(a) for a in range(1, 11)]
    print("\nDirect cohort check: annual survival = count(y+1, a) / count(y, a-1), ages 1-10")
    rows = []
    for y in w.index[1:]:
        prev = w.loc[y - 1]
        r = [w.loc[y, str(a)] / prev["<1" if a == 1 else str(a - 1)] for a in range(1, 11)]
        rows.append(pd.Series(r, index=single, name=y))
    coh = pd.DataFrame(rows)
    print(coh.round(4).to_string())
    print(f"  mean over all = {coh.to_numpy().mean():.4f}; "
          f"fitted logistic s(a) at ages 1-10: {sv.annual[:10].min():.4f}-{sv.annual[:10].max():.4f}")

    # --- Implied removals ----------------------------------------------------------------
    rec = []
    for y in D.new_registration_years():
        if y - 1 not in cum.index or y not in cum.index:
            continue
        nr = D.new_registrations(y)
        growth = cum[y] - cum[y - 1]
        rec.append({"year": y, "new_registrations": nr, "stock_prev": cum[y - 1], "stock": cum[y],
                    "stock_growth": growth, "removals": nr - growth,
                    "removal_rate": (nr - growth) / cum[y - 1]})
    rem = pd.DataFrame(rec).set_index("year")
    snap_rem = []
    for y in rem.index:
        if y in snap_tot.index and y - 1 in snap_tot.index:
            snap_rem.append((rem.loc[y, "new_registrations"] - (snap_tot[y] - snap_tot[y - 1])) / snap_tot[y - 1])
        else:
            snap_rem.append(np.nan)
    rem["removal_rate_snapshot_totals"] = snap_rem
    rem.to_csv(OUT / "removals.csv")
    print("\nImplied removals = new registrations - stock growth (cumulative-file stock):")
    print(rem.assign(removal_rate=rem.removal_rate.map(pct),
                     removal_rate_snapshot_totals=rem.removal_rate_snapshot_totals.map(lambda v: "" if pd.isna(v) else pct(v)))
          .to_string())
    nr25, lt1 = D.new_registrations(2025), w.loc[2025, "<1"]
    print(f"  2025 new registrations {nr25:,} vs snapshot '<1 year' {lt1:,}: {nr25 / lt1 - 1:+.2%}")
    print(f"  Rebuilt new cars vs new registrations: " + ", ".join(
        f"{y}: {rb.new[y]:,.0f} vs {D.new_registrations(y):,}" for y in rem.index if y in rb.new.index))

    # --- Sensitivity: L = 20 --------------------------------------------------------------
    L_short = P.get(SURVIVAL_CASES["short_life"]["L"])  # P73
    sv_s = F.logistic(L_short, fit.beta)
    pred_s = F.predicted_band_shares(stock, L_short, fit.beta, years)
    err_s = 100 * (pred_s - observed)
    rb_s = F.rebuild(stock, sv_s)
    print(f"\nSensitivity: short life L = {L_short} with fitted beta = {fit.beta:.4f}")
    print("  S(a): " + "  ".join(f"{a}: {sv_s.cumulative[a]:.3f}" for a in (10, 15, 20, 25, 30)))
    print(f"  Band-share RMSE {np.sqrt((err_s.to_numpy() ** 2).mean()):.2f} pp "
          f"(vs {fit.rmse * 100:.2f} fitted); max |diff| {err_s.abs().to_numpy().max():.2f} pp; "
          f"rebuilt 2025 mean age {rb_s.mean_age(2025):.2f}")

    # --- Save -----------------------------------------------------------------------------
    payload = {
        "L": fit.L, "beta": fit.beta, "rmse_share": fit.rmse, "rss": fit.rss, "n_obs": fit.n_obs,
        "max_age": F.MAX_AGE, "snapshot_years": years, "scaled_years": list(rb.scaled_years),
        "mean_age_2025_rebuilt": rb.mean_age(2025),
        "S": {str(a): float(S[a]) for a in (10, 15, 20, 25, 30, 35, 40)},
        "short_life_case": {"L": L_short, "beta": fit.beta},
        "fleet_size_N_2025": F.fleet_size(),
        "notes": "1989 steady-state start; 2020-2025 snapshot totals replace the cumulative file.",
    }
    (OUT / "survival_fit.json").write_text(json.dumps(payload, indent=2))
    pd.DataFrame({"age": np.arange(len(S)), "S_fitted": S, "s_fitted": np.r_[np.nan, sv.annual],
                  "S_short_life": sv_s.cumulative, "s_short_life": np.r_[np.nan, sv_s.annual]}
                 ).to_csv(OUT / "survival_curve.csv", index=False)
    pd.DataFrame({"age": np.arange(len(S)), "rebuilt_2025": rb.ages[2025],
                  "start_fleet_2025": F.starting_fleet(sv)}).to_csv(OUT / "rebuilt_age_2025.csv", index=False)
    print(f"\nSaved to {OUT}/: survival_fit.json, survival_fit_table.csv, survival_curve.csv, "
          "rebuilt_age_2025.csv, removals.csv")


if __name__ == "__main__":
    main()
