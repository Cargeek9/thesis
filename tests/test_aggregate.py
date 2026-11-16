"""Tests for thesis.aggregate (see 'Tests the code must pass' in CLAUDE.md)."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from thesis import aggregate as A
from thesis import fleet as F
from thesis import vehicles as V
from thesis.scenarios import T0, T_END, WINDOW_END, AfterDecision

M0 = 10_673_120.0
M_FUEL = 7.2e6
E_EV, E_HEV, E_ECO = 107.3466, 2162.3 / 27.8, 2162.3 / 23.3
KM, L = 15_000, 20


@pytest.fixture
def flat():
    # Fixed 20-year life (P66 sensitivity basis) for the closed-form checks
    return A.AggSetup(alpha=0.0, thai_scenario="flat", flat_km=KM, per_car_basis="fixed")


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
    lt = A.lifetime(replace(main, per_car_basis="fixed"), "hybrid", 2026)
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
    th = A.AggSetup(alpha=0.0, ev_build="th", delta_other=1e6, thai_scenario="flat", flat_km=KM,
                    per_car_basis="fixed")
    assert A.lifetime(th, "ev", 2026).total == pytest.approx(M0 + 1e6 + L * KM * E_EV)


# --- Crossover -----------------------------------------------------------------


def test_flat_grid_no_crossover(flat):
    # Constant grid: Dolphin 107.35 g/km vs hybrid 77.78 never crosses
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


# --- Fleet: calendar-year accounting -------------------------------------------

SV = F.logistic(29.0, 0.34)  # explicit curve: tests do not depend on outputs/


@pytest.fixture
def fleet_setup():
    return A.AggSetup(alpha=0.5, survival=SV)


def _fixed_life_setup(**kw):
    # Every car lives exactly L years; window covers the whole life of every car sold
    # in the decision years (2026..2037 + L - 1).
    base = dict(alpha=0.5, survival=F.fixed_life(L), service_life=L, window_end=T_END + L - 1,
                after_decision=AfterDecision.FIXED, after_mix=(("gasoline", 1.0),))
    base.update(kw)
    return A.AggSetup(**base)


def _small_start(sv, n=1000.0):
    return {"existing_gasoline": sv.steady_state(n)}


@pytest.mark.parametrize("gain, gap", [(0.0, "face_value"), (0.01, "nedc_analogue")])
def test_calendar_accounting_equals_sum_of_lifetimes(gain, gap):
    s = _fixed_life_setup(efficiency_gain=gain, gap_case=gap)
    mix = {y: {A.TYPES[(y - T0) % 3]: 0.6, A.TYPES[(y - T0 + 1) % 3]: 0.4} for y in range(T0, T_END + 1)}
    res = A.fleet_plan(s, mix=mix, start=_small_start(s.survival))
    c = res.by_cohort
    new = c[c["type"].isin(A.TYPES) & (c["model_year"] <= T_END)]
    expected = sum(res.sales.loc[y, k] * A.lifetime(s, k, y).total
                   for y in range(T0, T_END + 1) for k in A.TYPES)
    assert new[["production", "driving"]].to_numpy().sum() == pytest.approx(expected, rel=1e-10)
    # per cohort too
    for (y, k), g in new.groupby(["model_year", "type"]):
        assert g[["production", "driving"]].to_numpy().sum() == pytest.approx(
            res.sales.loc[y, k] * A.lifetime(s, k, y).total, rel=1e-10)


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("gap", ["face_value", "wltp_era", "nedc_analogue"])
def test_fleet_without_links_reproduces_crossover(alpha, gap):
    s = _fixed_life_setup(alpha=alpha, gap_case=gap)
    res = A.fleet_plan(s, choices=("ev", "hybrid"), start=_small_start(s.survival))
    assert res.first_ev_year == A.crossover(s).year
    tab = A.lifetime_table(s)
    for t in range(T0, T_END + 1):
        best = "ev" if tab.loc[t, "ev"] < tab.loc[t, "hybrid"] else "hybrid"
        assert res.mix.loc[t, best] == 1.0


def test_cohort_cost_with_fixed_life_is_lambda():
    s = _fixed_life_setup(efficiency_gain=0.01)
    for k in A.TYPES:
        assert A.cohort_cost(s, k, 2030) == pytest.approx(A.lifetime(s, k, 2030).total)


def test_fleet_size_and_sales(fleet_setup):
    res = A.fleet_plan(fleet_setup, mix={"ev": 0.5, "hybrid": 0.5})
    n = F.fleet_size()
    np.testing.assert_allclose(res.fleet.total_stock().to_numpy(), n)
    np.testing.assert_allclose(res.sales.sum(axis=1).to_numpy(), res.fleet.retirements.to_numpy())
    assert list(res.emissions.index) == list(range(T0, WINDOW_END["default"] + 1))


def test_sales_do_not_depend_on_mix(fleet_setup):
    a = A.fleet_plan(fleet_setup, mix={"ev": 1.0})
    b = A.fleet_plan(fleet_setup, mix={"gasoline": 1.0})
    np.testing.assert_allclose(a.fleet.retirements, b.fleet.retirements)
    pd.testing.assert_frame_equal(A.retirements_table(fleet_setup), a.retirements)


def test_optimal_mix_beats_alternatives(fleet_setup):
    opt = A.fleet_plan(fleet_setup, choices=("ev", "hybrid"))
    for m in ({"ev": 1.0}, {"hybrid": 1.0}, {"ev": 0.5, "hybrid": 0.5}):
        assert opt.total <= A.fleet_plan(fleet_setup, mix=m).total * (1 + 1e-12)


def test_after_decision_rules(fleet_setup):
    # Default (P81, 11/16/2026): no repeat of the 2037 mix; each later cohort is the
    # planner's separable choice, whatever was set for 2026-2037.
    assert fleet_setup.after_decision is AfterDecision.OPTIMIZE
    mix = {y: {"gasoline": 1.0} for y in range(T0, T_END + 1)}
    opt = A.fleet_plan(fleet_setup, mix=mix)
    for y in (2038, 2050, 2080):
        best = A.best_type(fleet_setup, y)
        assert opt.mix_all.loc[y, best] == 1.0
    assert opt.mix_all.loc[T_END, "gasoline"] == 1.0
    # a constant mix applies in every window year (e.g. the 2025-mix baseline)
    const = A.fleet_plan(fleet_setup, mix={"ev": 0.5, "hybrid": 0.5})
    assert (const.mix_all["ev"] == 0.5).all()
    fixed = replace(fleet_setup, after_decision=AfterDecision.FIXED, after_mix=(("gasoline", 1.0),))
    fx = A.fleet_plan(fixed, mix=mix)
    assert fx.sales.loc[T_END + 1:, ["ev", "hybrid"]].to_numpy().sum() == 0
    with pytest.raises(ValueError):
        replace(fleet_setup, after_decision=AfterDecision.FIXED)


@pytest.mark.parametrize("end", [2050, 2055, 2080])
def test_window_sensitivities(fleet_setup, end):
    res = A.fleet_plan(replace(fleet_setup, window_end=end), mix={"ev": 1.0})
    assert res.emissions.index[-1] == end
    assert res.emissions.index[0] == T0


def test_production_counted_in_year_built(fleet_setup):
    res = A.fleet_plan(fleet_setup, mix={"ev": 1.0})
    for y in (2026, 2040):
        assert res.production.loc[y, "ev"] == pytest.approx(res.sales.loc[y, "ev"] * A.production(fleet_setup, "ev", y))
    assert res.production[["gasoline", "hybrid"]].to_numpy().sum() == 0


def test_existing_fleet_driving_and_gap_rule(fleet_setup):
    res = A.fleet_plan(fleet_setup, mix={"ev": 1.0})
    st = res.fleet.stock["existing_gasoline"].loc[2026].to_numpy()
    km = A.km_vector(fleet_setup, len(st))
    e60 = V.fuel_car_g_per_km("fleet_average")
    assert res.driving.loc[2026, "existing_gasoline"] == pytest.approx((st * km).sum() * e60)
    # P58 gap reaches P60 only with the sensitivity flag
    g = replace(fleet_setup, gap_case="nedc_analogue")
    assert A.fleet_plan(g, mix={"ev": 1.0}).driving.loc[2026, "existing_gasoline"] == pytest.approx(
        res.driving.loc[2026, "existing_gasoline"])
    gs = replace(g, fleet_gap_sensitivity=True)
    assert A.fleet_plan(gs, mix={"ev": 1.0}).driving.loc[2026, "existing_gasoline"] == pytest.approx(
        1.39 * res.driving.loc[2026, "existing_gasoline"])


def test_start_shares(fleet_setup):
    s = replace(fleet_setup, start_shares=(("existing_gasoline", 0.8), ("existing_hybrid", 0.15), ("existing_ev", 0.05)))
    res = A.fleet_plan(s, mix={"ev": 1.0})
    tot = res.fleet.stock["existing_hybrid"].loc[2026].sum() / res.fleet.stock["existing_gasoline"].loc[2026].sum()
    assert tot == pytest.approx(0.15 / 0.8)
    with pytest.raises(ValueError):
        replace(fleet_setup, start_shares=(("existing_gasoline", 0.5),))


def test_model_year_efficiency_in_fleet(fleet_setup):
    g = replace(fleet_setup, efficiency_gain=0.01, thai_scenario="flat")
    res = A.fleet_plan(g, mix={"ev": 1.0})
    c = res.by_cohort.set_index(["year", "type", "model_year"])
    st = res.fleet.stock["ev"]
    km = A.km_vector(g, st.shape[1])
    for my in (2026, 2030):
        a = 2035 - my
        expect = st.loc[2035, a] * km[a] * V.dolphin_g_per_km(2035, "flat", model_year=my, gain=0.01)
        assert c.loc[(2035, "ev", my), "driving"] == pytest.approx(expect)


def test_fleet_input_checks(fleet_setup):
    with pytest.raises(ValueError):
        A.fleet_plan(fleet_setup, mix={"ev": 0.5})
    with pytest.raises(ValueError):
        A.fleet_plan(fleet_setup, mix={2026: {"ev": 1.0}})
    with pytest.raises(NotImplementedError):
        A.fleet_plan(fleet_setup, links="learning")
    with pytest.raises(ValueError):
        replace(fleet_setup, window_end=2030)


# --- Planner (item 2) -------------------------------------------------------------


@pytest.mark.parametrize("thai", ["main", "base"])
@pytest.mark.parametrize("gap", ["face_value", "nedc_analogue"])
def test_planner_never_worse_than_single_type_plans(thai, gap):
    s = A.AggSetup(alpha=0.5, survival=SV, thai_scenario=thai, gap_case=gap)
    opt = A.fleet_plan(s)
    for k in A.TYPES:
        assert opt.total <= A.fleet_plan(s, mix={k: 1.0}).total * (1 + 1e-12)


def test_planner_uses_survival_and_window_not_lambda(monkeypatch):
    # The planner never calls the per-car full-life Lambda.
    s = A.AggSetup(alpha=0.5, survival=SV)
    monkeypatch.setattr(A, "lifetime", lambda *a, **k: (_ for _ in ()).throw(AssertionError("Lambda used")))
    A.fleet_plan(s)


@pytest.mark.parametrize("alpha", [0.0, 1.0])
def test_planner_matches_lifetime_flat_grid_whole_life(alpha):
    # Flat grid, no gap, every car lives exactly L years, window covers every whole life:
    # the planner's choice each year is the per-car lifetime (Lambda) comparison.
    s = _fixed_life_setup(alpha=alpha, thai_scenario="flat", china_scenario="reference",
                          gap_case="face_value")
    res = A.fleet_plan(s, start=_small_start(s.survival))
    tab = A.lifetime_table(s)
    for t in range(T0, T_END + 1):
        assert res.mix.loc[t, tab.loc[t].idxmin()] == 1.0


# --- Small-car scope: plug-ins and starting fleet ---------------------------------------------------


def test_phev_placeholder_uses_hybrid(fleet_setup):
    for y in (2026, 2040):
        assert A.g_per_km(fleet_setup, "existing_phev", y, 2020) == A.g_per_km(fleet_setup, "existing_hybrid", y, 2020)
    assert "phev" not in A.TYPES


def test_default_start_fleet_by_fuel(fleet_setup):
    from thesis import dlt_data as D

    start = A.start_fleet(fleet_setup)
    assert set(start) == set(A.EXISTING_TYPES)
    totals = D.by_fuel_type(D.fuel_stock())
    for k in D.FUEL_TYPES:
        assert start[f"existing_{k}"].sum() == pytest.approx(totals[k])
    assert sum(v.sum() for v in start.values()) == pytest.approx(F.fleet_size())
    assert not any("diesel" in k for k in A.STOCK_TYPES)


# --- Long window and 2026-2050 reporting (P81) -----------------------------------------


def test_default_window_2080_and_reporting_total(fleet_setup):
    res = A.fleet_plan(fleet_setup, mix={"ev": 1.0})
    assert res.window == (T0, 2080)
    assert res.reporting_total == pytest.approx(res.emissions.loc[:2050, "total"].sum())
    assert res.reporting_total < res.total
    assert set(res.totals()) == {"total_2026_2080", "total_2026_2050"}
    # same simulation: the 2050-window run has the same 2026-2050 emissions
    short = A.fleet_plan(replace(fleet_setup, window_end=2050), mix={"ev": 1.0})
    assert short.total == pytest.approx(res.reporting_total)
    assert set(short.totals()) == {"total_2026_2050"}



# --- Survival-weighted per-car Lambda (item 3) -----------------------------------------


def test_survival_lambda_closed_form_flat():
    s = A.AggSetup(alpha=0.0, thai_scenario="flat", flat_km=KM, survival=SV)
    years = SV.cumulative.sum()  # expected years in service
    lt = A.lifetime(s, "ev", 2030)
    assert lt.total == pytest.approx(M0 + KM * E_EV * years)
    assert lt.years_counted == pytest.approx(years)
    assert A.lifetime(s, "hybrid", 2030).total == pytest.approx(M_FUEL + KM * E_HEV * years)


def test_survival_lambda_formula_p57_and_grid():
    s = A.AggSetup(alpha=0.5, survival=SV, efficiency_gain=0.01)
    S = SV.cumulative
    expect = A.production(s, "ev", 2030) + sum(
        S[a] * V.annual_km(a) * A.g_per_km(s, "ev", 2030 + a, 2030) for a in range(len(S)) if V.annual_km(a) > 0)
    assert A.lifetime(s, "ev", 2030).total == pytest.approx(expect)


def test_survival_lambda_is_default_and_uses_register_curve():
    s = A.AggSetup(alpha=0.5)
    assert s.per_car_basis == "survival"
    assert A.lifetime(s, "hybrid", 2026).years_counted == pytest.approx(F.survival_case("fitted").cumulative.sum())


def test_fixed_life_sensitivities_16_and_20():
    for life in (16, 20):
        s = A.AggSetup(alpha=0.0, thai_scenario="flat", flat_km=KM, per_car_basis="fixed", service_life=life)
        assert A.lifetime(s, "hybrid", 2026).total == pytest.approx(M_FUEL + life * KM * E_HEV)
    with pytest.raises(ValueError):
        A.lifetime(A.AggSetup(alpha=0.5), "ev", 2030, truncate=True)


@pytest.mark.parametrize("thai", ["main", "base", "vre_plus", "vre_plus_bess"])
@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("gap", ["face_value", "wltp_era", "nedc_analogue"])
def test_planner_first_ev_year_equals_survival_crossover(thai, alpha, gap):
    # Long window (P81, 2080), every cohort chosen separately: the planner's switch to EVs
    # is the per-car survival-weighted crossover in every case, with no exceptions.
    s = A.AggSetup(alpha=alpha, thai_scenario=thai, gap_case=gap)
    assert s.window_end == WINDOW_END["default"] and s.per_car_basis == "survival"
    res = A.fleet_plan(s, choices=("ev", "hybrid"))
    assert res.first_ev_year == A.crossover(s).year
    tab = A.lifetime_table(s)
    for t in range(T0, T_END + 1):  # and every headline year matches Lambda
        assert res.mix.loc[t, "ev" if tab.loc[t, "ev"] < tab.loc[t, "hybrid"] else "hybrid"] == 1.0


def test_base_grid_20pct_gap_planner_switches_in_2037():
    # The case that used to differ under the repeat-2037 rule.
    s = A.AggSetup(alpha=0.5, thai_scenario="base", gap_case="wltp_era")
    res = A.fleet_plan(s, choices=("ev", "hybrid"))
    assert A.crossover(s).year == 2037
    assert res.first_ev_year == 2037


def test_long_window_cohort_cost_equals_lambda():
    # P57 is 0 km from age 30, so the 2080 window holds all driving of cohorts to 2050.
    s = A.AggSetup(alpha=0.5)
    for k in A.TYPES:
        for y in (2026, 2037, 2050):
            assert A.cohort_cost(s, k, y) == pytest.approx(A.lifetime(s, k, y).total)
