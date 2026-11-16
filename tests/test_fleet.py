"""Tests for thesis.fleet: survival curve, rebuild and calibration, fixed-size stock model."""

import numpy as np
import pandas as pd
import pytest

from thesis import dlt_data as D
from thesis import fleet as F

L_TEST, BETA_TEST = 29.0, 0.34


@pytest.fixture(scope="module")
def sv():
    return F.logistic(L_TEST, BETA_TEST)


# --- Survival curve ------------------------------------------------------------


@pytest.mark.parametrize("L, beta", [(29.1, 0.343), (20, 0.343), (10, 1.5), (40, 0.05)])
def test_survival_properties(L, beta):
    s = F.logistic(L, beta)
    S = s.cumulative
    assert S[0] == 1.0
    assert len(S) == F.MAX_AGE + 1
    assert np.all(np.diff(S) <= 0)
    assert np.all((s.annual >= 0) & (s.annual <= 1))


def test_survival_formula():
    S = F.logistic_S(29.0, 0.34)
    raw = lambda a: 1 - 1 / (1 + np.exp(-0.34 * (a - 29.0)))  # noqa: E731
    assert S[25] == pytest.approx(raw(25) / raw(0))
    assert F.logistic(29.0, 0.34).annual[24] == pytest.approx(raw(25) / raw(24))  # s(25)
    assert S[29] == pytest.approx(0.5 / raw(0))


def test_fixed_life():
    s = F.fixed_life(20)
    assert s.cumulative[19] == 1 and s.cumulative[20] == 0
    assert s.mean_life() == 20


# --- Rebuild and calibration -----------------------------------------------------


def test_rebuild_matches_totals_and_flags_2004(sv):
    stock = D.stock_for_rebuild()
    rb = F.rebuild(stock, sv)
    for y in stock.index:
        assert rb.ages[y].sum() == pytest.approx(stock[y])
    assert 2004 in rb.scaled_years
    assert rb.new[2004] == 0
    assert (rb.new.dropna() >= 0).all()


def test_rebuild_first_year_is_steady_state(sv):
    stock = pd.Series([1000.0, 1000.0, 1000.0], index=[2000, 2001, 2002])
    rb = F.rebuild(stock, sv)
    for y in stock.index:
        np.testing.assert_allclose(rb.ages[y], sv.steady_state(1000.0), atol=1e-9)


@pytest.mark.parametrize("L, beta", [(24.0, 0.45), (32.0, 0.25)])
def test_calibration_recovers_known_parameters(L, beta):
    stock = D.stock_for_rebuild()
    years = list(range(2020, 2026))
    synthetic = F.predicted_band_shares(stock, L, beta, years)
    fit = F.fit_survival(stock, synthetic)
    assert fit.L == pytest.approx(L, abs=1e-3)
    assert fit.beta == pytest.approx(beta, abs=1e-4)
    assert fit.rmse < 1e-6


# --- Starting fleet -------------------------------------------------------------


def test_starting_fleet_matches_2025_snapshot(sv):
    x = F.starting_fleet(sv)
    w = D.age_bands_wide().loc[2025]
    assert x.sum() == pytest.approx(12_522_390)  # all รย.1 cars, diesel included
    np.testing.assert_allclose(F.band_shares_from_ages(x), (w[list(D.BAND_LABELS)] / w.sum()).to_numpy())
    assert x[0] == pytest.approx(500_764)
    # split bands follow the rebuilt 2025 shape
    rb = F.rebuild(D.stock_for_rebuild(), sv).ages[2025]
    np.testing.assert_allclose(x[11:16] / x[11:16].sum(), rb[11:16] / rb[11:16].sum())


# --- Stock model ---------------------------------------------------------------


TYPES = ("old", "a", "b")


def test_fleet_size_constant_and_sales_equal_retirements(sv):
    start = {"old": F.starting_fleet(sv)}
    n = start["old"].sum()
    mix = lambda y: {"a": 0.3, "b": 0.7}  # noqa: E731
    fs = F.simulate(start, sv, range(2026, 2051), mix, TYPES)
    np.testing.assert_allclose(fs.total_stock().to_numpy(), n)
    np.testing.assert_allclose(fs.sales.sum(axis=1).to_numpy(), fs.retirements.to_numpy())
    np.testing.assert_allclose(fs.sales["a"] / fs.retirements, 0.3)
    assert fs.sales["old"].sum() == 0
    tab = fs.retirements_table()
    assert list(tab.columns) == ["retirements", "share_of_fleet", "new_sales"]


def test_steady_state_reproduces_itself(sv):
    ss = sv.steady_state(12_522_390)
    fs = F.simulate({"old": ss}, sv, [2026], lambda y: {"a": 1.0}, TYPES)
    total = sum(fs.stock[k].loc[2026].to_numpy() for k in TYPES)
    np.testing.assert_allclose(total, ss, rtol=1e-12)


def test_cars_at_max_age_all_retire():
    sv = F.logistic(29.0, 0.34)
    start = np.zeros(F.MAX_AGE + 1)
    start[F.MAX_AGE] = 100.0
    fs = F.simulate({"old": start}, sv, [2026], lambda y: {"a": 1.0}, TYPES)
    assert fs.retirements[2026] == pytest.approx(100.0)
    assert fs.stock["a"].loc[2026, 0] == pytest.approx(100.0)


def test_cohorts_keep_type(sv):
    fs = F.simulate({"old": sv.steady_state(1000)}, sv, [2026, 2027], lambda y: {"a": 1.0} if y == 2026 else {"b": 1.0}, TYPES)
    assert fs.stock["a"].loc[2027, 1] == pytest.approx(fs.sales.loc[2026, "a"] * sv.annual[0])
    assert fs.stock["a"].loc[2027, 0] == 0


def test_bad_mix_rejected(sv):
    with pytest.raises(ValueError):
        F.simulate({"old": sv.steady_state(10)}, sv, [2026], lambda y: {"a": 0.5}, TYPES)
    with pytest.raises(ValueError):
        F.simulate({"old": sv.steady_state(10)}, sv, [2026], lambda y: {"zzz": 1.0}, TYPES)


# --- Register and code agree -------------------------------------------------------


def test_calibration_matches_register():
    """Rerun the survival calibration on the DLT data; it must agree with P71 and P72."""
    from thesis import params as P
    from thesis.scenarios import SURVIVAL_CASES

    fit = F.fit_survival(D.stock_for_rebuild(), F.observed_band_shares())
    reg = SURVIVAL_CASES["fitted"]
    assert fit.L == pytest.approx(P.get(reg["L"]), abs=0.5)
    assert fit.beta == pytest.approx(P.get(reg["beta"]), abs=0.01)


def test_survival_cases_read_register():
    from thesis import params as P

    s = F.survival_case("short_life")
    assert s.cumulative == pytest.approx(F.logistic_S(P.get("P73"), P.get("P72")))
    assert P.get("P73") == 20


def test_fleet_size_register_matches_dlt(sv):
    # P74: end-2025 รย.1 stock excluding diesel, computed from the DLT files
    by = F.starting_fleet_by_type(sv)
    assert F.fleet_size() == 8_661_292
    assert sum(v.sum() for v in by.values()) == pytest.approx(F.fleet_size(), abs=0.5)


# --- Starting fleet by fuel type --------------------------------------------------


def test_starting_fleet_by_type_totals(sv):
    by = F.starting_fleet_by_type(sv)
    totals = D.by_fuel_type(D.fuel_stock())
    for k in D.FUEL_TYPES:
        assert by[k].sum() == pytest.approx(totals[k], rel=1e-9)
    assert set(by) == set(D.FUEL_TYPES)
    assert min(v.min() for v in by.values()) >= 0


def test_starting_fleet_recent_ages_use_registration_mix(sv):
    by = F.starting_fleet_by_type(sv)
    ages = F.starting_fleet(sv)
    for r in D.fuel_newreg_years():
        a = 2025 - r
        mix = D.fuel_mix(D.fuel_newreg(r), include_excluded=True)  # diesel share removed
        assert by["ev"][a] == pytest.approx(ages[a] * mix["ev"])
    # older ages share one mix
    old = max(2025 - r for r in D.fuel_newreg_years()) + 1
    assert by["gasoline"][old] / ages[old] == pytest.approx(by["gasoline"][old + 10] / ages[old + 10])


def test_starting_fleet_only_2025_file_warns(sv, monkeypatch):
    monkeypatch.setattr(D, "fuel_newreg_years", lambda: [2025])
    with pytest.warns(UserWarning, match="ages 1-4 use the residual"):
        by = F.starting_fleet_by_type(sv)
    totals = D.by_fuel_type(D.fuel_stock())
    assert by["hybrid"].sum() == pytest.approx(totals["hybrid"])
