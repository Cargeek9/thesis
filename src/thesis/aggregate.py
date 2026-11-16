"""Aggregate model: lifetime emissions of new cars, the EV-hybrid crossover, and the fleet.

Lifetime emissions of a new car of type k bought in year t (model year t):

    Lambda_k(t) = M_k(t) + sum_{a=0}^{A_max} S(a) * m(a + 1) * e_k(t + a; model year t)

  S: survival curve (P71/P72), A_max = P80; m(a + 1) = V.annual_km(a) (P57 convention).
  Sensitivity (per_car_basis="fixed"): S(a) = 1 for a < L (P66: 20 or 16), else 0.

- k in {"gasoline" (P62 eco car + P47), "hybrid" (P25 Honda City + P48), "ev" (Dolphin)}.
  The EV is China-built (M_CN) or Thai-built (M_TH, needs delta_other): setup.ev_build.
- mileage: P57 by the new car's age, or flat_km (P27 cases).
- e_k: well-to-wheel g/km; fuel cars take the P58 gap (both are ECO Sticker figures); all
  types get the same P67 model-year gain; the Dolphin charges on the Thai grid.
- Grids after 2037: Thai and Chinese both frozen at 2037 (scenarios.BeyondPath).

Crossover = first t with Lambda_EV(t) < Lambda_HEV(t) (also available against gasoline).

Per-car diagnostics: lifetime() is the expected lifetime emissions under the survival
curve (default; same S, max age and mileage as the fleet), or a fixed life of
service_life years (per_car_basis="fixed", P66 16/20 sensitivities; truncate=True gives the
old option (a) version). Crossover uses lifetime().

Fleet model: calendar-year accounting (as in Milovanoff et al.'s fleet_lca_f.R)
    Fixed fleet of N cars (end-2025 รย.1 stock), aged each year by the fitted survival
    curve (thesis.fleet); new sales = retirements, split by the planner's mix. Then

        total = sum_{y=2026}^{W} [ sum_k sales(y, k) M_k(y)
                                  + sum_{a, k} stock(y, a, k) m(a + 1) e_k(y; model year y - a) ]

    production counted in the year built; driving by end-of-year stock (P57: a car aged a
    at the end of y is in its (a+1)-th year and drives m(a + 1) = V.annual_km(a)).
    Every cohort in the window is chosen separately (P81, 11/16/2026); 2026-2037 are the
    headline decision years. (Option: a fixed mix after 2037.)
    Window W = 2080 by default (P81); the planner's choices are made on it. From the same
    simulation the 2026-2050 total is reported as the policy-relevant total
    (FleetResult.reporting_total; totals() labels both). Window ends 2050 and 2055 are
    sensitivities showing the truncation effect. Both grids frozen at 2037 after 2037.
    This replaces end-of-horizon options (a)/(b) in the aggregate model (the individual
    model keeps them).

    Starting fleet types are "existing_*" (built before 2026; production not counted;
    no P67 gain), by fuel and age from the DLT fuel files (fleet.starting_fleet_by_type):
    existing_gasoline = P60 fleet average (P58 gap only with fleet_gap_sensitivity:
    basis unclear), existing_hybrid = P25 + gap, existing_ev =
    Dolphin, existing_phev = P25 + gap (PLACEHOLDER: plug-ins get the hybrid's per-km
    emissions; no PHEV consumption or charging share yet). Plug-ins are not a new-car
    choice.
    New types: gasoline, hybrid, ev (as in Lambda).

    Optimal mix: survival is the same for every type, so retirements and sales do not
    depend on the mix, and total emissions are linear in each year's shares with no links
    between years. Every cohort's sales go to the type with the lowest windowed per-car
    cohort cost (production + survival-weighted driving inside the window). With the 2080
    window (P57 is 0 km from age 30) the cohort cost of every cohort to 2050 equals the
    survival-weighted Lambda, so the planner's first EV year is the per-car crossover. Learning by doing (links
    between years) is pending its parameters.

All emissions in grams CO2e.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from thesis import fleet as F
from thesis import vehicles as V
from thesis.scenarios import (
    DECISION_YEARS,
    DEFAULT_AFTER_DECISION,
    DEFAULT_BEYOND_PATH,
    DEFAULT_SERVICE_LIFE,
    DEFAULT_START_SHARES,
    DEFAULT_SURVIVAL,
    EFFICIENCY_GAIN,
    REAL_WORLD_GAP,
    REPORTING_END,
    T0,
    T_END,
    WINDOW_END,
    AfterDecision,
    BeyondPath,
)

TYPES = ("gasoline", "hybrid", "ev")  # new cars (small-car scope; no diesel)
# Built before 2026; one per in-scope DLT fuel type (dlt_data.FUEL_TYPES).
EXISTING_TYPES = ("existing_gasoline", "existing_hybrid", "existing_ev", "existing_phev")
STOCK_TYPES = EXISTING_TYPES + TYPES
_FUEL_CAR_MODEL = {"gasoline": "eco_car", "hybrid": "honda_city"}  # P62, P25


@dataclass(frozen=True, kw_only=True)
class AggSetup:
    """One aggregate-model scenario. alpha (P69) is required (no point estimate)."""

    alpha: float
    ev_build: str = "cn"  # "cn" (M_CN) or "th" (M_TH)
    delta_other: float | None = None  # P70, grams; required if ev_build == "th"
    service_life: int = DEFAULT_SERVICE_LIFE  # P66: 20 default, 16 sensitivity
    gap_case: str = "face_value"  # P58; report all three
    thai_scenario: str = "main"
    china_scenario: str = "reference"
    consumption: str = "base"  # Dolphin case (P03/P04/P06)
    efficiency_gain: float = EFFICIENCY_GAIN["base"]  # P67, every type
    battery_factor: str | float = "central"  # P64
    flat_km: float | None = None  # P27 case; overrides P57 if set
    beyond: BeyondPath = DEFAULT_BEYOND_PATH
    horizon_end: int = T_END  # last decision / crossover year (2037)
    # Per-car Lambda: "survival" (default, expected life under the survival curve) or
    # "fixed" (every car lives service_life years: P66 16/20 sensitivities)
    per_car_basis: str = "survival"
    # Fleet model (calendar-year accounting)
    survival: str | F.Survival = DEFAULT_SURVIVAL  # case in scenarios.SURVIVAL_CASES
    window_end: int = WINDOW_END["default"]  # P81: 2080; 2050 and 2055 sensitivities
    reporting_end: int = REPORTING_END  # P81: policy-relevant total 2026-2050
    after_decision: AfterDecision = DEFAULT_AFTER_DECISION
    after_mix: tuple[tuple[str, float], ...] | None = None  # for AfterDecision.FIXED
    # None: by fuel from DLT (default); or uniform shares of EXISTING_TYPES at every age
    start_shares: tuple[tuple[str, float], ...] | None = DEFAULT_START_SHARES
    fleet_gap_sensitivity: bool = False  # apply P58 gap to the unclear-basis P60 fleet average

    def __post_init__(self):
        if self.ev_build not in ("cn", "th"):
            raise ValueError("ev_build must be 'cn' or 'th'")
        if self.ev_build == "th" and self.delta_other is None:
            raise ValueError("Thai-built EV needs delta_other (P70, grams)")
        if self.window_end < self.horizon_end:
            raise ValueError("window_end must be >= the last decision year")
        if self.per_car_basis not in ("survival", "fixed"):
            raise ValueError("per_car_basis must be 'survival' or 'fixed'")
        if self.reporting_end < T0:
            raise ValueError("reporting_end must be >= T0")
        if self.start_shares is not None:
            shares = dict(self.start_shares)
            if set(shares) - set(EXISTING_TYPES) or not np.isclose(sum(shares.values()), 1.0):
                raise ValueError(f"start_shares must be shares of {EXISTING_TYPES} summing to 1")
        if AfterDecision(self.after_decision) is AfterDecision.FIXED:
            if self.after_mix is None:
                raise ValueError("AfterDecision.FIXED needs after_mix")
            _check_mix(dict(self.after_mix))

    @property
    def gap(self) -> float:
        return REAL_WORLD_GAP[self.gap_case]


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


def km_by_age(setup: AggSetup, age: int) -> float:
    """km driven by a new car in the year it has `age` completed years (P57 or flat)."""
    return float(setup.flat_km) if setup.flat_km is not None else V.annual_km(age)


def g_per_km(setup: AggSetup, k: str, t: int, model_year):
    """Use-phase g/km in calendar year t of a type-k car of the given model year.

    k may be a new type (TYPES) or an existing-fleet type (EXISTING_TYPES; model year and
    P67 gain ignored: fuel economy constant with age). model_year may be an array.
    """
    if k == "existing_gasoline":
        return V.fuel_car_g_per_km("fleet_average", setup.gap, setup.fleet_gap_sensitivity)
    if k in ("existing_hybrid", "existing_phev"):
        # existing_phev: PLACEHOLDER, the hybrid's per-km emissions (see module docstring)
        return V.fuel_car_g_per_km("honda_city", setup.gap)
    if k == "existing_ev":
        return V.dolphin_g_per_km(t, setup.thai_scenario, setup.consumption, beyond=setup.beyond)
    if k == "ev":
        return V.dolphin_g_per_km(
            t, setup.thai_scenario, setup.consumption,
            model_year=model_year, gain=setup.efficiency_gain, beyond=setup.beyond,
        )
    if k in _FUEL_CAR_MODEL:
        return V.fuel_car_g_per_km(
            _FUEL_CAR_MODEL[k], setup.gap, model_year=model_year, gain=setup.efficiency_gain,
        )
    raise ValueError(f"Unknown type {k!r}; expected one of {TYPES}")


def production(setup: AggSetup, k: str, t: int) -> float:
    """Full production emissions of a new type-k car built in year t, g CO2e."""
    if k == "ev":
        if setup.ev_build == "cn":
            return V.production_cn(
                t, setup.alpha, setup.china_scenario, setup.battery_factor, setup.beyond
            )
        return V.production_th(
            t, setup.alpha, setup.delta_other, setup.thai_scenario, setup.battery_factor, setup.beyond
        )
    if k in _FUEL_CAR_MODEL:
        return V.production_new_fuel_car(k)
    raise ValueError(f"Unknown type {k!r}; expected one of {TYPES}")


# ---------------------------------------------------------------------------
# Lifetime emissions Lambda_k(t)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Lifetime:
    production: float
    use: float
    km: float  # expected lifetime km (survival-weighted), or km over the fixed life
    years_counted: float  # expected years in service (sum of S(a)), or the fixed life

    @property
    def total(self) -> float:
        return self.production + self.use


def _survival_weighted_use(setup: AggSetup, k: str, t: int, n: int) -> tuple[float, float, float]:
    """(use g, km, years) of one car of type k bought in t over ages 0..n-1, weighted by S."""
    S = survival_of(setup).cumulative[:n]
    km = km_vector(setup, len(survival_of(setup).cumulative))[:n]
    e = np.array([g_per_km(setup, k, t + a, t) for a in range(n)], dtype=float)
    return float((S * km * e).sum()), float((S * km).sum()), float(S.sum())


@lru_cache(maxsize=None)
def lifetime(setup: AggSetup, k: str, t: int, truncate: bool = False) -> Lifetime:
    """Lambda_k(t), per-car lifetime emissions of a new type-k car bought in year t.

    per_car_basis "survival" (default): expected lifetime emissions under the survival
    curve (P71/P72, max age P80):
        Lambda_k(t) = M_k(t) + sum_{a=0}^{A_max} S(a) m(a + 1) e_k(t; grid of t + a)
    This is the planner's cohort cost with an unlimited window.
    per_car_basis "fixed" (sensitivity): every car lives exactly L = service_life years
    (P66: 20, or 16). truncate=True (fixed only) applies the old option (a): count only
    years <= horizon_end and charge production M * (years counted) / L.
    """
    if setup.per_car_basis == "survival":
        if truncate:
            raise ValueError("truncate applies only to per_car_basis='fixed'")
        n = len(survival_of(setup).cumulative)
        use, km, yrs = _survival_weighted_use(setup, k, t, n)
        return Lifetime(production=production(setup, k, t), use=use, km=km, years_counted=yrs)
    L = setup.service_life
    n = min(L, setup.horizon_end - t + 1) if truncate else L
    if n < 1:
        raise ValueError(f"Car bought in {t} has no years inside the horizon")
    kms = [km_by_age(setup, a) for a in range(n)]
    use = sum(d * g_per_km(setup, k, t + a, t) for a, d in enumerate(kms))
    m = production(setup, k, t) * (n / L)
    return Lifetime(production=m, use=use, km=sum(kms), years_counted=n)


def lifetime_table(setup: AggSetup, years=None, truncate: bool = False) -> pd.DataFrame:
    """Lambda_k(t) in grams, one row per purchase year, one column per type."""
    years = range(T0, setup.horizon_end + 1) if years is None else years
    return pd.DataFrame(
        {k: [lifetime(setup, k, t, truncate).total for t in years] for k in TYPES},
        index=pd.Index(list(years), name="year"),
    )


@dataclass(frozen=True)
class Crossover:
    year: int | None  # first year with Lambda_EV < Lambda_against; None if none in range
    first_year_searched: int
    against: str

    @property
    def at_start(self) -> bool:
        """EV already lower in the first year searched: crossover is at or before it."""
        return self.year == self.first_year_searched

    def __str__(self) -> str:
        if self.year is None:
            return f"no crossover vs {self.against} by the end of the range"
        if self.at_start:
            return f"EV already below {self.against} in {self.year} (crossover at or before)"
        return f"{self.year}"


def crossover(setup: AggSetup, against: str = "hybrid", years=None, truncate: bool = False) -> Crossover:
    """First purchase year t with Lambda_EV(t) < Lambda_against(t).

    Default range t0..T. Full-life Lambda unless truncate=True (option a).
    """
    years = list(range(T0, setup.horizon_end + 1) if years is None else years)
    for t in years:
        if lifetime(setup, "ev", t, truncate).total < lifetime(setup, against, t, truncate).total:
            return Crossover(t, years[0], against)
    return Crossover(None, years[0], against)


# ---------------------------------------------------------------------------
# Fleet model: calendar-year accounting
# ---------------------------------------------------------------------------


def _check_mix(m: dict) -> dict:
    if set(m) - set(TYPES):
        raise ValueError(f"mix types must be in {TYPES}; got {set(m)}")
    if any(v < 0 for v in m.values()) or not np.isclose(sum(m.values()), 1.0):
        raise ValueError(f"mix shares must be >= 0 and sum to 1; got {m}")
    return m


def survival_of(setup: AggSetup) -> F.Survival:
    s = setup.survival
    return s if isinstance(s, F.Survival) else F.survival_case(s)


def window_years(setup: AggSetup) -> range:
    return range(T0, setup.window_end + 1)


def decision_years(setup: AggSetup) -> range:
    return range(DECISION_YEARS.start, setup.horizon_end + 1)


@lru_cache(maxsize=None)
def _km_by_age(flat_km: float | None, n_ages: int) -> np.ndarray:
    if flat_km is not None:
        return np.full(n_ages, float(flat_km))
    with warnings.catch_warnings():  # fleet_plan warns with the number of cars affected
        warnings.simplefilter("ignore", V.MileageFloorWarning)
        return np.asarray(V.annual_km(np.arange(n_ages)), dtype=float)


def km_vector(setup: AggSetup, n_ages: int) -> np.ndarray:
    """km in year y driven by a car aged a at the end of y (a = 0..n_ages-1): m(a + 1)."""
    return _km_by_age(setup.flat_km, n_ages)


def start_fleet(setup: AggSetup, survival: F.Survival | None = None) -> dict[str, np.ndarray]:
    """End-2025 stock by type and age: by DLT fuel type (default), or the DLT age
    snapshot split by uniform start_shares."""
    sv = survival_of(setup) if survival is None else survival
    by_type = F.starting_fleet_by_type(sv)
    if setup.start_shares is None:
        return {f"existing_{k}": v for k, v in by_type.items()}
    base = sum(by_type.values())  # in-scope (non-diesel) fleet by age
    return {k: base * sh for k, sh in setup.start_shares}


@lru_cache(maxsize=None)
def cohort_cost(setup: AggSetup, k: str, y: int) -> float:
    """Windowed emissions per car of new type k sold in year y: M_k(y) (in the year built)
    + sum_j S(j) m(j + 1) e_k(y + j; model year y), for y + j <= window_end.
    With a window covering every age it equals the survival-weighted Lambda_k(y)."""
    n = min(len(survival_of(setup).cumulative), setup.window_end - y + 1)
    return production(setup, k, y) + _survival_weighted_use(setup, k, y, n)[0]


def _mix_fn(setup: AggSetup, decisions: dict[int, dict], choices=TYPES):
    """Mix by year: `decisions` where given; other years follow setup.after_decision
    (OPTIMIZE: the planner's separable choice for that cohort; FIXED: after_mix)."""
    after = AfterDecision(setup.after_decision)

    def mix(y: int) -> dict:
        if y in decisions:
            return decisions[y]
        if after is AfterDecision.FIXED and y > max(decision_years(setup)):
            return dict(setup.after_mix)
        return {best_type(setup, y, choices): 1.0}

    return mix


def best_type(setup: AggSetup, y: int, choices=TYPES) -> str:
    """Type with the lowest windowed cohort cost for new cars sold in year y."""
    cost = {k: cohort_cost(setup, k, y) for k in choices}
    return min(cost, key=cost.get)


def optimal_mix(setup: AggSetup, choices=TYPES, start=None) -> dict[int, dict]:
    """Emissions-minimizing mix for every cohort (all sales to one type per year).

    THE PLANNER'S SOLUTION. Without learning by doing nothing links years, and survival is
    the same for every type, so each year's sales are fixed by retirements and the
    calendar-year total is a sum of independent per-year terms, each linear in that
    year's shares. The exact optimum is therefore separable: give each year's new cars
    the type with the lowest emissions over the rest of the accounting window, i.e.
    cohort_cost = production in the year built + driving in each window year the cohort
    survives, weighted by survival S(j). This uses calendar-year accounting and the
    survival curve, NOT the per-car Lambda (lifetime()). Every cohort in the window is
    chosen this way (P81, 11/16/2026); 2026-2037 are the headline decision years. Under
    AfterDecision.FIXED, years after 2037 take after_mix instead. Learning by doing will
    break separability. `start` is unused (sales do not affect the choice) and kept for
    callers.
    """
    choices = tuple(choices)
    years = list(window_years(setup))
    if AfterDecision(setup.after_decision) is AfterDecision.FIXED:
        years = list(decision_years(setup))
    return {y: {best_type(setup, y, choices): 1.0} for y in years}


@dataclass(frozen=True)
class FleetResult:
    mix: pd.DataFrame  # headline decision years (2026-2037) x type: share of new sales
    fleet: F.FleetStock  # stock by type and age, sales, retirements (window years)
    production: pd.DataFrame  # year x type, g CO2e (new cars, counted in the year built)
    driving: pd.DataFrame  # year x stock type, g CO2e
    by_cohort: pd.DataFrame  # year, type, model_year, production, driving (g CO2e)
    _reporting_end: int = REPORTING_END

    @property
    def mix_all(self) -> pd.DataFrame:
        """Share of new sales by type in every window year (incl. after 2037)."""
        return self.fleet.sales[list(TYPES)].div(self.fleet.sales[list(TYPES)].sum(axis=1), axis=0)

    @property
    def emissions(self) -> pd.DataFrame:
        """Year x {production, driving, total}, g CO2e."""
        p, d = self.production.sum(axis=1), self.driving.sum(axis=1)
        return pd.DataFrame({"production": p, "driving": d, "total": p + d})

    @property
    def total(self) -> float:
        """Total over the whole accounting window (default 2026-2080, P81)."""
        return float(self.production.to_numpy().sum() + self.driving.to_numpy().sum())

    def total_through(self, year: int) -> float:
        """Total over 2026..year, from the same simulation."""
        return float(self.emissions.loc[:year, "total"].sum())

    @property
    def window(self) -> tuple[int, int]:
        return int(self.emissions.index[0]), int(self.emissions.index[-1])

    @property
    def reporting_total(self) -> float:
        """Policy-relevant total 2026-reporting_end (P81: 2026-2050), same simulation.
        If the window ends earlier, the whole window."""
        return self.total_through(self._reporting_end)

    def totals(self) -> dict[str, float]:
        """Both totals, labeled with their years, in grams."""
        a, b = self.window
        r = min(self._reporting_end, b)
        return {f"total_{a}_{b}": self.total, f"total_{a}_{r}": self.reporting_total}

    @property
    def sales(self) -> pd.DataFrame:
        return self.fleet.sales[list(TYPES)]

    @property
    def retirements(self) -> pd.DataFrame:
        return self.fleet.retirements_table()

    @property
    def first_ev_year(self) -> int | None:
        ev = self.mix["ev"]
        hit = ev[ev > 0]
        return int(hit.index[0]) if len(hit) else None


def fleet_plan(setup: AggSetup, mix=None, choices=TYPES, start=None, links=None) -> FleetResult:
    """Simulate the fixed fleet over the accounting window and add up its emissions.

    mix: None -> optimal_mix over `choices` (every cohort in the window chosen
    separately); a dict {type: share} used in EVERY window year (e.g. the 2025-mix
    baseline); or {year: {type: share}} for each decision year 2026-2037, with later
    years following the setup's AfterDecision rule (OPTIMIZE: planner's choice over
    `choices`; FIXED: after_mix).
    start: override the starting fleet {stock type: stock by age} (tests); default is
    the DLT 2025 fleet by fuel and age (or uniform setup.start_shares).
    """
    if links is not None:
        raise NotImplementedError("Learning by doing is pending its parameters")
    sv = survival_of(setup)
    start = start_fleet(setup, sv) if start is None else start
    dec = list(decision_years(setup))
    if mix is None:
        decisions = optimal_mix(setup, choices, start)
    elif all(isinstance(k, str) for k in mix):
        decisions = {y: _check_mix(dict(mix)) for y in window_years(setup)}
    else:
        if sorted(mix) != dec:
            raise ValueError(f"mix must give every decision year {dec[0]}-{dec[-1]}")
        decisions = {int(y): _check_mix(dict(m)) for y, m in mix.items()}

    years = list(window_years(setup))
    fs = F.simulate(start, sv, years, _mix_fn(setup, decisions, tuple(choices)), STOCK_TYPES)
    A = sv.max_age + 1
    ages = np.arange(A)
    km = km_vector(setup, A)
    floored = km <= 0
    if floored.any():
        cars = sum(fs.stock[k].loc[:, floored].to_numpy().sum(axis=1) for k in STOCK_TYPES)
        if cars.max() > 0:
            warnings.warn(
                f"P57 mileage floored at 0 km from age {int(ages[floored][0])}: up to "
                f"{cars.max():,.0f} registered cars ({cars.max() / fs.total_stock().iloc[0]:.1%} "
                "of the fleet) drive 0 km in some year (linear curve extrapolated)",
                V.MileageFloorWarning,
                stacklevel=2,
            )

    prod = pd.DataFrame(0.0, index=fs.sales.index, columns=list(TYPES))
    drive = pd.DataFrame(0.0, index=fs.sales.index, columns=list(STOCK_TYPES))
    recs = []
    for y in years:
        for k in TYPES:
            n = fs.sales.loc[y, k]
            if n > 0:
                m = n * production(setup, k, y)
                prod.loc[y, k] = m
                recs.append((y, k, y, m, 0.0))
        for k in STOCK_TYPES:
            st = fs.stock[k].loc[y].to_numpy()
            live = st > 0
            if not live.any():
                continue
            a = ages[live]
            e = np.broadcast_to(np.asarray(g_per_km(setup, k, y, y - a), dtype=float), a.shape)
            d = st[live] * km[live] * e
            drive.loc[y, k] = d.sum()
            recs += [(y, k, int(y - ai), 0.0, float(di)) for ai, di in zip(a, d)]
    by_cohort = (
        pd.DataFrame(recs, columns=["year", "type", "model_year", "production", "driving"])
        .groupby(["year", "type", "model_year"], as_index=False).sum()
    )
    mix_df = pd.DataFrame(
        [[decisions[y].get(k, 0.0) for k in TYPES] for y in dec],
        index=pd.Index(dec, name="year"), columns=list(TYPES),
    )
    return FleetResult(mix_df, fs, prod, drive, by_cohort, setup.reporting_end)


def retirements_table(setup: AggSetup) -> pd.DataFrame:
    """Retirements (= new sales) per year in the accounting window; mix-independent."""
    sv = survival_of(setup)
    fs = F.simulate(start_fleet(setup, sv), sv, window_years(setup), lambda y: {"gasoline": 1.0}, STOCK_TYPES)
    return fs.retirements_table()
