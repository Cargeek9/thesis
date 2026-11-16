"""Tests for thesis.vehicles (see 'Tests the code must pass' in CLAUDE.md)."""

import warnings

import numpy as np
import pytest

from thesis import params as P
from thesis import vehicles as V
from thesis.scenarios import REAL_WORLD_GAP, T0

# --- Driving -----------------------------------------------------------------


def test_annual_km_convention():
    # First year of a new car (0 completed years) is m(1) = 20,991.61 - 685.22
    assert V.annual_km(0) == pytest.approx(20_306.39)
    # Register note: ~14,139 km "at age 10" = m(10) = the year starting at 9 completed years
    assert V.annual_km(9) == pytest.approx(14_139.41)
    assert V.annual_km(np.arange(3)).shape == (3,)


def test_annual_km_floor_warns():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert V.annual_km(29) > 0  # last positive year, no warning
    with pytest.warns(V.MileageFloorWarning, match=r"\[30, 35\]"):
        km = V.annual_km([10, 30, 35])
    assert km[0] > 0 and km[1] == 0 and km[2] == 0
    with pytest.warns(V.MileageFloorWarning):  # warns again on a repeat call
        V.annual_km(30)


def test_negative_age_raises():
    with pytest.raises(ValueError):
        V.annual_km(-1)


# --- Fuel cars ---------------------------------------------------------------


def test_E20_wtw():
    assert V.fuel_wtw_g_per_L() == pytest.approx(2162.3)


def test_honda_city_face_value_matches_P26():
    e = V.fuel_car_g_per_km("honda_city")
    assert e == pytest.approx(77.78, abs=0.005)
    assert e == pytest.approx(P.get("P26"), abs=0.05)  # register rounds P26 to 77.8


def test_honda_city_gap_cases():  # P26 note: ~93.3 at 20%, ~108.1 at 39%
    assert V.fuel_car_g_per_km("honda_city", gap=REAL_WORLD_GAP["wltp_era"]) == pytest.approx(93.34, abs=0.05)
    assert V.fuel_car_g_per_km("honda_city", gap=REAL_WORLD_GAP["nedc_analogue"]) == pytest.approx(108.11, abs=0.05)


def test_gap_follows_tag():
    gap = REAL_WORLD_GAP["nedc_analogue"]
    # Older car (illustrative): never changes with the gap, with or without the flag
    base = V.fuel_car_g_per_km("older_car")
    assert V.fuel_car_g_per_km("older_car", gap=gap) == base
    assert V.fuel_car_g_per_km("older_car", gap=gap, gap_sensitivity=True) == base
    # Fleet average (unclear basis): only with the sensitivity flag
    fa = V.fuel_car_g_per_km("fleet_average")
    assert V.fuel_car_g_per_km("fleet_average", gap=gap) == fa
    assert V.fuel_car_g_per_km("fleet_average", gap=gap, gap_sensitivity=True) == pytest.approx(fa * 1.39)
    # ECO Sticker cars: always
    eco = V.fuel_car_g_per_km("eco_car")
    assert V.fuel_car_g_per_km("eco_car", gap=gap) == pytest.approx(eco * 1.39)


def test_same_gain_for_every_new_car_type():
    f = 0.99**5
    assert V.fuel_car_g_per_km("eco_car", model_year=2031, gain=0.01) == pytest.approx(V.fuel_car_g_per_km("eco_car") * f)
    assert V.fuel_car_g_per_km("honda_city", model_year=2031, gain=0.01) == pytest.approx(V.fuel_car_g_per_km("honda_city") * f)
    assert V.dolphin_kwh_per_km(model_year=2031, gain=0.01) == pytest.approx(V.dolphin_kwh_per_km() * f)


def test_other_incumbents():
    assert V.fuel_car_g_per_km("older_car") == pytest.approx(216.23)
    assert V.fuel_car_g_per_km("fleet_average") == pytest.approx(0.0786 * 2162.3)  # L/100 km input
    assert V.fuel_car_g_per_km("eco_car") == pytest.approx(2162.3 / 23.3)


def test_model_year_gain():
    assert V.model_year_factor(T0, 0.01) == 1
    assert V.model_year_factor(2030, 0.01) == pytest.approx(0.99**4)
    assert V.fuel_car_g_per_km("eco_car", model_year=2030, gain=0.0) == V.fuel_car_g_per_km("eco_car")


# --- Dolphin -----------------------------------------------------------------


def test_dolphin_today_and_flat_grid():
    assert V.dolphin_g_per_km(2025) == pytest.approx(107.35, abs=0.005)
    assert np.allclose(V.dolphin_g_per_km(np.arange(2026, 2045), thai_scenario="flat"), 107.3466)


def test_dolphin_cases_and_gain():
    assert V.dolphin_kwh_per_km("high") == pytest.approx(0.241)  # P06 highway, not P05 cold
    assert V.dolphin_kwh_per_km("low") == pytest.approx(0.167)
    assert V.dolphin_kwh_per_km(model_year=2028, gain=0.01) == pytest.approx(0.193 * 0.99**2)


def test_break_even_gap_P59():
    gap = V.dolphin_g_per_km(2025) / V.fuel_car_g_per_km("honda_city") - 1
    assert gap == pytest.approx(P.get("P59"), abs=0.0005)


def test_constant_grid_payback_older_car():
    saving = V.fuel_car_g_per_km("older_car") - V.dolphin_g_per_km(2025, thai_scenario="flat")
    assert V.m0_icct() / saving == pytest.approx(98_030, rel=1e-4)


def test_honda_city_no_payback_today():
    assert V.fuel_car_g_per_km("honda_city") < V.dolphin_g_per_km(2025, thai_scenario="flat")


# --- Production --------------------------------------------------------------


def test_m0():
    assert V.m0_icct() == pytest.approx(10_673_120)
    assert V.m0_icct() == pytest.approx(P.get("P10"), abs=0.005e6)  # P10 cross-check only
    assert V.m0_icct("low") == pytest.approx(6.5e6 + 60.48 * 52_000)
    assert V.m0_icct("high") == pytest.approx(6.5e6 + 60.48 * 173_000)
    assert V.m0_green_ncap() == pytest.approx(11.88e6)


def test_production_cn_limits():
    m0 = V.m0_icct()
    assert V.production_cn(2024, 0.7) == pytest.approx(m0)  # s = 2024: grid equals P16
    assert V.production_cn(T0, 1.0) == pytest.approx(m0 * 0.8888)  # 2026 slightly below M0
    assert V.production_cn(T0, 1.0, china_scenario="slow") == pytest.approx(m0 * 0.9121)
    assert np.allclose(V.production_cn(np.arange(2026, 2038), 0.0), m0)  # alpha = 0
    assert V.production_cn(2035, 1.0) < V.production_cn(2030, 1.0) < m0  # cleaner grid


def test_production_th_limits():
    m0 = V.m0_icct()
    assert V.production_th(2030, 0.0, 0.0) == pytest.approx(m0)
    assert V.production_th(2030, 0.0, 1e6) == pytest.approx(m0 + 1e6)
    import thesis.grids as G

    expected = m0 * G.intensity("Thailand", "main", 2030) / P.get("P16")
    assert V.production_th(2030, 1.0, 0.0) == pytest.approx(expected)
    assert V.production_th(2030, 1.0, 0.0) == pytest.approx(m0 * 556.2 * 0.666 / 577.7)


def test_threshold_map_shape():
    alpha, delta = P.sweep("P69"), P.sweep("P70")
    m = V.production_th(2030, alpha[:, None], delta[None, :])
    assert m.shape == (21, 41)
    diff = m - V.production_cn(2030, alpha)[:, None]
    assert diff[0, 20] == pytest.approx(0.0)  # alpha = 0, delta = 0: no difference


def test_alpha_out_of_range():
    with pytest.raises(ValueError):
        V.production_cn(2030, 1.2)


def test_new_fuel_car_production():
    assert V.production_new_fuel_car("gasoline") == pytest.approx(7.2e6)
    assert V.production_new_fuel_car("hybrid") == pytest.approx(7.2e6)


# --- Diesel (P75, P76, P77) --------------------------------------------------------


def test_diesel_wtw():
    assert V.fuel_wtw_g_per_L("b7") == pytest.approx(2550.4 + 367.2)
    assert V.fuel_car_g_per_km("diesel_car") == pytest.approx(2917.6 * 0.0808)
    assert V.fuel_car_g_per_km("diesel_car") == pytest.approx(236, abs=0.5)


def test_diesel_gap_rule_like_P60():
    gap = REAL_WORLD_GAP["nedc_analogue"]
    base = V.fuel_car_g_per_km("diesel_car")
    assert V.fuel_car_g_per_km("diesel_car", gap=gap) == base
    assert V.fuel_car_g_per_km("diesel_car", gap=gap, gap_sensitivity=True) == pytest.approx(base * 1.39)


def test_e20_unchanged_by_fuel_argument():
    assert V.fuel_wtw_g_per_L() == V.fuel_wtw_g_per_L("e20") == pytest.approx(2162.3)
