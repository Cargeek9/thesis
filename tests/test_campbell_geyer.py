"""Loose check against Campbell and Geyer (2026), Science 393: 591-595 (S22).

CLAUDE.md: "retiring an average SUV at year 2 gives about a 3-year carbon payback;
retiring a class-leading hybrid is near zero benefit above about 400 kg CO2/MWh grid
intensity (loose check; their inputs differ)."

The numbers below (400 g/kWh, 3 years) are CHECK VALUES from the paper, not model inputs;
the tolerances are wide on purpose because the paper's inputs differ from ours.
"""

import pytest

from thesis import params as P
from thesis import vehicles as V

CG_HYBRID_THRESHOLD = 400.0  # g CO2/kWh (= kg/MWh), Campbell and Geyer
CG_SUV_PAYBACK_YEARS = 3.0  # retiring an average SUV at year 2


# --- Hybrid threshold: uses register inputs only -------------------------------


def test_hybrid_break_even_grid_near_400():
    # Honda City (P25, class-leading hybrid) vs Dolphin (P03), well-to-wheel, face value
    g_star = V.break_even_grid("honda_city")
    assert g_star == pytest.approx(77.781 / 0.193, rel=1e-3)  # about 403 g/kWh
    assert g_star == pytest.approx(CG_HYBRID_THRESHOLD, rel=0.10)


def test_hybrid_near_zero_benefit_at_400():
    # At 400 g/kWh the per-km saving from retiring the hybrid is under 2% of its emissions
    # (with P23 = 1.7881 it is +0.6 g/km, under 1%), and a few percent above 400 it is
    # non-positive: production emissions are never recovered.
    e_hev = V.fuel_car_g_per_km("honda_city")
    saving = e_hev - V.dolphin_kwh_per_km() * CG_HYBRID_THRESHOLD
    assert abs(saving) < 0.02 * e_hev
    assert e_hev - V.dolphin_kwh_per_km() * CG_HYBRID_THRESHOLD * 1.025 <= 0


def test_hybrid_threshold_moves_with_gap():
    # A real-world gap raises the threshold (the hybrid is dirtier than its sticker);
    # report it under all three P58 cases, as for every hybrid-dependent result.
    face = V.break_even_grid("honda_city")
    for gap in (0.20, 0.39):
        assert V.break_even_grid("honda_city", gap=gap) == pytest.approx(face * (1 + gap))


# --- SUV payback: needs US inputs that are not in the register yet -------------

# Register symbols the SUV check looks for. Add these rows (from S22) to enable it.
CG_SYMBOLS = {
    "suv_L_per_km": "fc_SUV_US",  # average US SUV real-world fuel use (L/100 km)
    "gasoline_wtw": "ef_gas_US",  # US gasoline well-to-wheel factor (kg CO2e/L)
    "grid": "g_US",  # US average grid intensity used by CG (kg CO2e/kWh)
    "km_age2": "d_US_age2",  # annual km of a 2-year-old US car (km/year)
}


def _by_symbol():
    return {p.symbol: p.id for p in P.load_register().values()}


def test_suv_retired_at_year_2_pays_back_in_about_3_years():
    ids = _by_symbol()
    missing = [s for s in CG_SYMBOLS.values() if s not in ids]
    if missing:
        pytest.skip(f"Campbell and Geyer US inputs not in register yet: {missing}")
    g = {k: P.get(ids[s]) for k, s in CG_SYMBOLS.items()}
    e_suv = g["gasoline_wtw"] * g["suv_L_per_km"]
    e_ev = V.dolphin_kwh_per_km() * g["grid"]
    years = V.m0_icct() / ((e_suv - e_ev) * g["km_age2"])
    # Loose: our Dolphin and M0 stand in for their EV, so allow a wide band.
    assert years == pytest.approx(CG_SUV_PAYBACK_YEARS, abs=1.5)
