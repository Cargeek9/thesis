"""Retirements (= new sales) per year in the fixed-size fleet, 2026-2055.

Fixed fleet N = end-2025 รย.1 stock; starting ages from the 2025 DLT snapshot (wide
bands split by the rebuilt 2025 distribution). Retirements do not depend on the new-car
mix (survival is the same for every type). Fitted survival and the L = 20 short-life case.

Needs outputs/survival_fit.json (scripts/calibrate_survival.py) until the survival rows
are in the register.

Run: uv run python scripts/fleet_retirements.py
"""

from __future__ import annotations

import pandas as pd

from thesis import aggregate as A
from thesis import fleet as F
from thesis.scenarios import SURVIVAL_CASES, WINDOW_END


def main() -> None:
    F.OUTPUTS_DIR.mkdir(exist_ok=True)
    tabs = {}
    for case in SURVIVAL_CASES:
        s = A.AggSetup(alpha=0.5, survival=case, window_end=WINDOW_END["long"])
        tabs[case] = A.retirements_table(s)[["retirements", "share_of_fleet"]]
    out = pd.concat(tabs, axis=1)
    out.to_csv(F.OUTPUTS_DIR / "retirements.csv")
    print(f"Fixed fleet N = {F.fleet_size():,} (end-2025 รย.1)")
    fmt = out.copy()
    for case in SURVIVAL_CASES:
        fmt[(case, "retirements")] = out[(case, "retirements")].map("{:,.0f}".format)
        fmt[(case, "share_of_fleet")] = out[(case, "share_of_fleet")].map("{:.2%}".format)
    print(fmt.to_string())
    print(f"\nSaved {F.OUTPUTS_DIR / 'retirements.csv'}")


if __name__ == "__main__":
    main()
