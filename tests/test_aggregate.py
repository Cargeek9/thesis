"""Tests for thesis.aggregate (see 'Tests the code must pass' in CLAUDE.md)."""

from dataclasses import replace

import numpy as np
import pytest

from thesis import aggregate as A
from thesis import vehicles as V
from thesis.scenarios import T0, T_END, EndOfHorizon

M0 = 10_673_120.0
M_FUEL = 7.2e6
E_EV, E_HEV, E_ECO = 107.3466, 2126.6 / 27.8, 2126.6 / 23.3
KM, L = 15_000, 20


@pytest.fixture
def flat():
    return A.AggSetup(alpha=0.0, thai_scenario="flat", flat_km=KM)


@pytest.fixture
def main():
    return A.AggSetup(alpha=0.5)


# --- Lambda ------------------------------------------------------------------


def test_flat_lifetimes_closed_form(flat):
    for t in (2026, 2033):
        assert A.lifetime(flat, "ev", t).total == pytest.approx(M0 + L * KM * E_EV)
        assert A.lifetime(flat, "hybrid", t).total == pytest.approx(M_FUEL + L * KM * E_HEV)
        assert A.lifetime(flat, "gasoline", t).total == pytest.approx(M_FUEL + L * KM * E_ECO)


def test_gap_applies_to_both_fuel_cars(flat):
    g = replace(flat, gap_case="nedc_analogue")
    assert A.lifetime(g, "hybrid", 2026).use == pytest.approx(L * KM * E_HEV * 1.39)
    assert A.lifetime(g, "gasoline", 2026).use == pytest.approx(L * KM * E_ECO * 1.39)
    assert A.lifetime(g, "ev", 2026).use == pytest.approx(A.lifetime(flat, "ev", 2026).use)


def test_model_year_gain_same_for_every_type(flat):
    g = replace(flat, efficiency_gain=0.01)
    for k in A.TYPES:
        assert A.lifetime(g, k, 2030).use == pytest.approx(A.lifetime(flat, k, 2030).use * 0.99**4)


def test_P57_mileage_by_new_car_age(main):
    lt = A.lifetime(main, "hybrid", 2026)
    assert lt.km == pytest.approx(sum(V.annual_km(a) for a in range(L)))
    assert lt.km == pytest.approx(20 * 20_991.61 - 685.22 * 210)


def test_truncated_lifetime_option_a(flat):
    lt = A.lifetime(flat, "ev", 2030, truncate=True)  # 2030-2037: 8 of 20 years
    assert lt.years_counted == 8
    assert lt.production == pytest.approx(M0 * 8 / 20)
    assert lt.use == pytest.approx(8 * KM * E_EV)


def test_thai_built_needs_delta():
    with pytest.raises(ValueError, match="delta_other"):
        A.AggSetup(alpha=0.5, ev_build="th")
    th = A.AggSetup(alpha=0.0, ev_build="th", delta_other=1e6, thai_scenario="flat", flat_km=KM)
    assert A.lifetime(th, "ev", 2026).total == pytest.approx(M0 + 1e6 + L * KM * E_EV)


# --- Crossover -----------------------------------------------------------------


def test_flat_grid_no_crossover(flat):
    # Constant grid: Dolphin 107.35 g/km vs hybrid 76.50 never crosses
    c = A.crossover(flat)
    assert c.year is None and "no crossover" in str(c)


def test_crossover_is_first_year_below(main):
    for gap in ("face_value", "wltp_era", "nedc_analogue"):
        s = replace(main, gap_case=gap)
        c = A.crossover(s)
        tab = A.lifetime_table(s)
        below = tab.index[tab["ev"] < tab["hybrid"]]
        assert c.year == (int(below[0]) if len(below) else None)


def test_at_start_flag(main):
    c = A.crossover(main, against="gasoline")
    if c.year == T0:
        assert c.at_start and "at or before" in str(c)


# --- Fleet ---------------------------------------------------------------------


@pytest.mark.parametrize("eoh", [EndOfHorizon.FULL_LIFE, EndOfHorizon.SPREAD])
@pytest.mark.parametrize("gap", ["face_value", "wltp_era", "nedc_analogue"])
def test_fleet_without_links_reproduces_crossover(main, eoh, gap):
    s = replace(main, gap_case=gap, end_of_horizon=eoh)
    truncate = eoh is EndOfHorizon.SPREAD
    retire = {t: 1000.0 for t in range(T0, T_END + 1)}
    res = A.fleet_plan(s, retire, choices=("ev", "hybrid"))
    assert res.first_ev_year == A.crossover(s, truncate=truncate).year
    tab = A.lifetime_table(s, truncate=truncate)
    for t in retire:  # every year's whole cohort goes to the lower-Lambda type
        best = "ev" if tab.loc[t, "ev"] < tab.loc[t, "hybrid"] else "hybrid"
        assert res.mix.loc[t, best] == 1000.0
    assert res.total == pytest.approx(sum(1000.0 * tab.loc[t, ["ev", "hybrid"]].min() for t in retire))


def test_fleet_scales_with_retirements(main):
    a = A.fleet_plan(main, {2026: 1.0, 2030: 2.0})
    b = A.fleet_plan(main, {2026: 10.0, 2030: 20.0})
    assert b.total == pytest.approx(10 * a.total)
    assert np.array_equal(a.mix.to_numpy() > 0, b.mix.to_numpy() > 0)


def test_fleet_input_checks(main):
    with pytest.raises(ValueError):
        A.fleet_plan(main, {2025: 1.0})
    with pytest.raises(ValueError):
        A.fleet_plan(main, {2026: -1.0})
    with pytest.raises(NotImplementedError):
        A.fleet_plan(main, {2026: 1.0}, links="learning")
