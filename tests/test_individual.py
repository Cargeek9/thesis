"""Tests for thesis.individual (see 'Tests the code must pass' in CLAUDE.md)."""

import warnings
from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from thesis import individual as I
from thesis import vehicles as V
from thesis.scenarios import T0, T_END, EndOfHorizon, MileageRule

M0 = 10_673_120.0
E_OLD, E_EV = 216.23, 107.3466  # older car WTW and Dolphin on P19, g/km
E_ECO = 2162.3 / 23.3  # new eco car (P62), the gasoline successor in the keep baseline
M_FUEL = 7.2e6  # P47 / P48
KM = 15_000
FULL = EndOfHorizon.FULL_LIFE


@pytest.fixture
def flat():
    """Constant grid, flat mileage, alpha = 0 (production = M0), L = 20, age 10."""
    return I.Setup(incumbent="older_car", alpha=0.0, thai_scenario="flat", flat_km=KM)


@pytest.fixture
def base():
    """Main Thai grid, household P57 mileage, incumbent age 10, L = 16."""
    return I.Setup(incumbent="older_car", alpha=0.5, delta_other=0.0, service_life=16)


# --- Setup ---------------------------------------------------------------------


def test_defaults_and_horizons(flat):
    assert flat.service_life == 20
    assert flat.incumbent_retirement == 2036  # age 10 in 2026 -> age 20 in 2036
    assert flat.end == T_END
    assert replace(flat, end_of_horizon=FULL).end == T_END + 19  # 2056
    assert list(flat.replacement_years) == list(range(2026, 2037))


def test_incumbent_age_must_be_below_L():
    with pytest.raises(ValueError):
        I.Setup(incumbent="older_car", alpha=0.0, incumbent_age=20)
    I.Setup(incumbent="older_car", alpha=0.0, incumbent_age=19)


def test_incumbent_must_retire_at_L(flat):
    with pytest.raises(ValueError, match="must be replaced by 2036"):
        I.pathway(flat, [])
    with pytest.raises(ValueError):
        I.pathway(flat, [(2037, "ev_cn")])
    I.pathway(flat, [(2036, "ev_cn")])


# --- Constant-grid answers ---------------------------------------------------


def test_flat_payback_older_car(flat):
    pb = I.payback(flat, "ev_cn", 2026)
    assert pb.km == pytest.approx(M0 / (E_OLD - E_EV), rel=1e-9)
    assert pb.km == pytest.approx(98_030, rel=1e-4)
    assert pb.years == pytest.approx(pb.km / KM)
    assert pb.paid_back and str(pb) == "6.5 years (98,023 km)"


def test_no_payback_within_remaining_life(flat):
    pb = I.payback(replace(flat, incumbent_age=17), "ev_cn", 2026)  # retires 2029
    assert not pb.paid_back and pb.years is None and pb.km is None
    assert pb.raw_years == pytest.approx(98_023 / KM, rel=1e-4)
    assert str(pb) == "no payback (needs 6.5 years; car retires in 3)"


def test_flat_payback_independent_of_purchase_year(flat):
    assert I.payback(flat, "ev_cn", 2030).raw_km == pytest.approx(I.payback(flat, "ev_cn", 2026).raw_km)


def test_honda_city_never_pays_back(flat):
    pb = I.payback(replace(flat, incumbent="honda_city"), "ev_cn", 2026)
    assert not pb.paid_back and pb.raw_years is None
    assert str(pb) == "no payback (never; car retires in 10)"


def test_flat_totals_option_a(flat):
    # Keep to age 20 (2026-2035), then a new eco car in 2036: 2 of 20 years in horizon
    assert I.like_for_like_plan(flat, "ev_cn", None) == ((2036, "gasoline"),)
    assert I.emissions(flat, "ev_cn", None) == pytest.approx(
        10 * KM * E_OLD + M_FUEL * 2 / 20 + 2 * KM * E_ECO
    )
    assert I.emissions(flat, "ev_cn", 2026) == pytest.approx(M0 * 12 / 20 + 12 * KM * E_EV)
    assert I.emissions(flat, "ev_cn", 2030) == pytest.approx(
        4 * KM * E_OLD + M0 * 8 / 20 + 8 * KM * E_EV
    )


def test_flat_totals_option_b(flat):
    b = replace(flat, end_of_horizon=FULL)  # 2026-2056, 31 years
    # EV 2026-2045 (full M0), then EV 2046-2056 (11 of 20 years)
    assert I.like_for_like_plan(b, "ev_cn", 2026) == ((2026, "ev_cn"), (2046, "ev_cn"))
    assert I.emissions(b, "ev_cn", 2026) == pytest.approx(M0 + M0 * 11 / 20 + 31 * KM * E_EV)
    # Keep to 2035, eco car 2036-2055 (full M), eco car 2056 (1 of 20)
    assert I.emissions(b, "ev_cn", None) == pytest.approx(
        10 * KM * E_OLD + M_FUEL + M_FUEL / 20 + 21 * KM * E_ECO
    )


def test_keep_baseline_successor_by_powertrain(flat):
    assert I.successor(flat) == "gasoline"
    assert I.successor(replace(flat, incumbent="fleet_average")) == "gasoline"
    hy = replace(flat, incumbent="honda_city")
    assert I.like_for_like_plan(hy, "ev_cn", None) == ((2036, "hybrid"),)


# --- Mileage rules -----------------------------------------------------------


def test_household_reference_pathway(base):
    keep = I.pathway(base, I.like_for_like_plan(base, "ev_cn", None)).km
    for s in (2026, 2029):
        assert np.array_equal(I.pathway(base, [(s, "ev_cn")]).km, keep)
    assert keep[0] == pytest.approx(V.annual_km(10))
    assert keep[2032 - T0] == pytest.approx(V.annual_km(0))  # incumbent retires at 16


def test_household_resets_every_L_and_never_floors(base):
    b = replace(base, end_of_horizon=FULL)  # 2026-2052
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = I.pathway(b, [(2026, "ev_cn"), (2042, "ev_cn")])
    assert p.km[2048 - T0] == pytest.approx(V.annual_km(0))  # 2032 + 16
    assert p.km.min() > 0


def test_rebound_resets_mileage(base):
    rb = replace(base, mileage_rule=MileageRule.REBOUND)
    p = I.pathway(rb, [(2029, "ev_cn")])
    keep = I.pathway(base, [(2029, "ev_cn")]).km
    assert np.array_equal(p.km[:3], keep[:3])
    assert p.km[3] == pytest.approx(V.annual_km(0))
    assert p.km[3] > keep[3]


# --- Production charge --------------------------------------------------------


def test_scrapped_inside_horizon_pays_full_M(flat):
    p = I.pathway(flat, [(2026, "hybrid"), (2030, "ev_cn")])
    assert p.production[0] == pytest.approx(7.2e6)  # hybrid scrapped in 2030: full
    assert p.production[4] == pytest.approx(M0 * 8 / 20)  # EV in service at T


def test_holding_past_service_life_rejected(flat):
    short = replace(flat, service_life=5, incumbent_age=0)
    with pytest.raises(ValueError, match="held 12 years"):
        I.pathway(short, [(2026, "ev_cn")])


def test_thai_built_needs_delta(flat):
    with pytest.raises(ValueError, match="delta_other"):
        I.emissions(flat, "ev_th", 2026)
    assert I.emissions(replace(flat, delta_other=1e6), "ev_th", 2026) == pytest.approx(
        I.emissions(flat, "ev_cn", 2026) + 1e6 * 12 / 20
    )


# --- Dynamic grid -------------------------------------------------------------


def test_cleaner_grid_shortens_payback(base):
    dyn = I.payback(base, "ev_cn", 2026)
    const = I.payback(replace(base, thai_scenario="flat"), "ev_cn", 2026)
    assert dyn.raw_km < const.raw_km


def test_best_year_is_argmin(base):
    s, totals = I.best_replacement_year(base, "ev_cn")
    assert totals[s] == min(totals.values())
    assert set(totals) == set(range(2026, 2033)) | {None}  # retires 2032 at L = 16
    assert I.in_near_term(2028) and not I.in_near_term(2031) and not I.in_near_term(None)


# --- Dynamic program -------------------------------------------------------------


def _all_plans(years, choices):
    for mask in product([False, True], repeat=len(years)):
        buy = [y for y, b in zip(years, mask) if b]
        for types in product(choices, repeat=len(buy)):
            yield tuple(zip(buy, types))


def _brute_force(setup, choices):
    best = (np.inf, None)
    for plan in _all_plans(list(setup.years), choices):
        try:
            best = min(best, (I.plan_total(setup, plan), plan))
        except ValueError:  # infeasible: incumbent past age L or car held past L
            continue
    return best


@pytest.mark.parametrize(
    "kw",
    [
        dict(incumbent="older_car", incumbent_age=10, service_life=16, horizon_end=2031),
        dict(incumbent="honda_city", gap_case="nedc_analogue", incumbent_age=10, service_life=16, horizon_end=2031),
        dict(incumbent="older_car", incumbent_age=14, service_life=16, horizon_end=2031),  # forced
        dict(incumbent="fleet_average", incumbent_age=2, service_life=4, horizon_end=2028,
             end_of_horizon=FULL),  # option b, 2026-2031, re-replacements
    ],
)
def test_dp_matches_brute_force(kw):
    setup = I.Setup(alpha=0.6, **kw)
    choices = ("ev_cn", "hybrid")
    brute = _brute_force(setup, choices)
    dp = I.optimal_plan(setup, choices=choices)
    assert dp.total == pytest.approx(brute[0])
    assert I.plan_total(setup, dp.plan) == pytest.approx(dp.total)


@pytest.mark.parametrize("eoh", [EndOfHorizon.SPREAD, FULL])
def test_dp_ev_only_equals_best_like_for_like(base, eoh):
    setup = replace(base, end_of_horizon=eoh)
    dp = I.optimal_plan(setup, choices=("ev_cn",))
    _, totals = I.best_replacement_year(setup, "ev_cn")
    assert dp.total == pytest.approx(min(v for s, v in totals.items() if s is not None))


def test_diesel_incumbent_keep_baseline(base):
    s = replace(base, incumbent="diesel_car")
    assert I.successor(s) == "diesel"
    assert I.plan_total(s, I.like_for_like_plan(s, "ev_cn", None)) > 0
