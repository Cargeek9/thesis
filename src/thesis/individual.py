"""Individual model: one owner of a working car decides when to replace it, and with what.

Pathway emissions with replacement in year s (t0 = 2026):

    E_p(s) = sum_{t<s} d_t e_I  +  M_p(s)  +  sum_{t>=s} d_t e_new,t  (+ later replacements)

The incumbent's production emissions are sunk. A *plan* is a sequence of purchases
[(year, car type), ...]. Maximum car age is the service life L (P66; default 20): the
incumbent must retire at age L, so it is used for at most L - a0 years, and every new car
is held at most L years.

Horizon and production charge (scenarios.EndOfHorizon):
    SPREAD (a, default)  horizon ends at T = 2037.
    FULL_LIFE (b)        common extended horizon to T + L - 1 for every pathway, Thai and
                         Chinese grids frozen at 2037; every car bought by T is counted
                         over its full life.
    In both, a car scrapped before the horizon end is charged its full M, and a car still
    in service at the horizon end is charged M * (years held in horizon) / L. Under (b)
    this means cars bought AFTER T (still in service at T + L - 1) use option (a)'s
    proportional rule.

Driving d_t (scenarios.MileageRule):
    HOUSEHOLD (base)  every pathway uses the km of a reference pathway that keeps the
                      incumbent to age L, then follows a new car's ages (resetting every
                      L years). Same driving in every pathway; never falls to zero.
    REBOUND           after a purchase in year b, d_t = m(t - b) (the new car's age).
    flat_km           if set, d_t = flat_km every year (P27 sensitivity cases).

E_p(s) (emissions): replace with p in year s, then like-for-like (p again) every L years.
s = None is the "keep" baseline: keep the incumbent to age L, then a NEW car of the same
powertrain at new-car efficiency (gasoline -> P62 eco car, hybrid -> P25 Honda City),
like-for-like every L years. Inside the dynamic program, by contrast, every purchase,
including the one forced by retirement at age L, is a free choice among the options.

Dynamic program (Kim et al. 2003), with i = the year a new car is bought:

    f(i) = min_{k, x} [ u_k(i, x) + f(i + x) ],   f(i) = 0 past the horizon,  1 <= x <= L

u_k(i, x) = production charge + use emissions of car type k bought in i and held x years.
The first stage keeps the sunk-cost incumbent until year s (at most its retirement year),
then f(s). The DP chooses type and timing of every re-replacement.

All emissions in grams CO2e.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from thesis import vehicles as V
from thesis.scenarios import (
    DEFAULT_BEYOND_PATH,
    DEFAULT_END_OF_HORIZON,
    DEFAULT_INCUMBENT_AGE,
    DEFAULT_MILEAGE_RULE,
    DEFAULT_SERVICE_LIFE,
    EFFICIENCY_GAIN,
    INCUMBENTS,
    NEAR_TERM_WINDOW,
    REAL_WORLD_GAP,
    T0,
    T_END,
    BeyondPath,
    EndOfHorizon,
    MileageRule,
)

INCUMBENT = "incumbent"
# New-car types: Dolphin built in China or Thailand; new hybrid (Honda City, P25 + P48);
# new gasoline eco car (P62 + P47).
NEW_CARS = ("ev_cn", "ev_th", "hybrid", "gasoline", "diesel")
_FUEL_CAR_MODEL = {"hybrid": "honda_city", "gasoline": "eco_car", "diesel": "diesel_car"}


@dataclass(frozen=True, kw_only=True)
class Setup:
    """Everything that defines one individual-model scenario.

    alpha (P69) is a threshold parameter with no point estimate, so it is required.
    delta_other (P70, grams) is required only for Thai-built Dolphins.
    """

    incumbent: str  # name in scenarios.INCUMBENTS
    alpha: float
    delta_other: float | None = None
    service_life: int = DEFAULT_SERVICE_LIFE  # P66: 20 default, 16 sensitivity
    incumbent_age: int = DEFAULT_INCUMBENT_AGE  # completed years in t0; 0..L-1
    gap_case: str = "face_value"  # P58 case
    gap_sensitivity: bool = False  # apply the gap to the fleet-average car too
    thai_scenario: str = "main"
    china_scenario: str = "reference"
    consumption: str = "base"  # Dolphin case (P03/P04/P06)
    efficiency_gain: float = EFFICIENCY_GAIN["base"]  # P67, every new car type
    battery_factor: str | float = "central"  # P64 case
    mileage_rule: MileageRule = DEFAULT_MILEAGE_RULE
    flat_km: float | None = None  # P27 case; overrides P57 if set
    end_of_horizon: EndOfHorizon = DEFAULT_END_OF_HORIZON
    beyond: BeyondPath = DEFAULT_BEYOND_PATH
    horizon_end: int = T_END  # T; option (b) extends to T + L - 1

    def __post_init__(self):
        if self.service_life < 1:
            raise ValueError("service_life must be >= 1")
        if not 0 <= self.incumbent_age <= self.service_life - 1:
            raise ValueError(f"incumbent_age must be in 0..{self.service_life - 1} (max age is L)")

    @property
    def gap(self) -> float:
        return REAL_WORLD_GAP[self.gap_case]

    @property
    def end(self) -> int:
        """Last year counted: T under (a), T + L - 1 under (b)."""
        if EndOfHorizon(self.end_of_horizon) is EndOfHorizon.FULL_LIFE:
            return self.horizon_end + self.service_life - 1
        return self.horizon_end

    @property
    def years(self) -> np.ndarray:
        return np.arange(T0, self.end + 1)

    @property
    def incumbent_retirement(self) -> int:
        """First year the incumbent can no longer be used (it reaches age L)."""
        return T0 + self.service_life - self.incumbent_age

    @property
    def replacement_years(self) -> range:
        """Feasible years for the first replacement."""
        return range(T0, min(self.end, self.incumbent_retirement) + 1)


def in_near_term(year: int | None) -> bool:
    """Whether a replacement year falls in the near-term window (P28 note: 2026-2030)."""
    return year is not None and year in NEAR_TERM_WINDOW


# ---------------------------------------------------------------------------
# Building blocks (cached: Setup is frozen and hashable)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=None)
def km(setup: Setup, t: int, bought: int | None = None) -> float:
    """km driven in year t by the car in use (bought in `bought`; None = incumbent)."""
    if setup.flat_km is not None:
        return float(setup.flat_km)
    L, a0 = setup.service_life, setup.incumbent_age
    if MileageRule(setup.mileage_rule) is MileageRule.REBOUND:
        age = a0 + (t - T0) if bought is None else t - bought
        return V.annual_km(age)
    # HOUSEHOLD: reference pathway, incumbent to age L, then new cars resetting every L
    r = setup.incumbent_retirement
    age = a0 + (t - T0) if t < r else (t - r) % L
    return V.annual_km(age)


@lru_cache(maxsize=None)
def g_per_km(setup: Setup, car: str, t: int, bought: int | None = None) -> float:
    """Use-phase g/km in year t of the incumbent or a new car bought in `bought`."""
    if car == INCUMBENT:
        return V.fuel_car_g_per_km(setup.incumbent, setup.gap, setup.gap_sensitivity)
    if car in ("ev_cn", "ev_th"):
        return V.dolphin_g_per_km(
            t,
            setup.thai_scenario,
            setup.consumption,
            model_year=bought,
            gain=setup.efficiency_gain,
            beyond=setup.beyond,
        )
    if car in _FUEL_CAR_MODEL:
        return V.fuel_car_g_per_km(
            _FUEL_CAR_MODEL[car], setup.gap, setup.gap_sensitivity,  # flag only reaches P77
            model_year=bought, gain=setup.efficiency_gain,
        )
    raise ValueError(f"Unknown car type {car!r}; expected {INCUMBENT!r} or one of {NEW_CARS}")


@lru_cache(maxsize=None)
def production(setup: Setup, car: str, bought: int) -> float:
    """Full production emissions of a new car bought in `bought`, g CO2e."""
    if car == "ev_cn":
        return V.production_cn(
            bought, setup.alpha, setup.china_scenario, setup.battery_factor, setup.beyond
        )
    if car == "ev_th":
        if setup.delta_other is None:
            raise ValueError("Thai-built Dolphin needs setup.delta_other (P70, grams)")
        return V.production_th(
            bought, setup.alpha, setup.delta_other, setup.thai_scenario, setup.battery_factor, setup.beyond
        )
    if car in _FUEL_CAR_MODEL:
        return V.production_new_fuel_car(car)
    raise ValueError(f"Unknown new car type {car!r}; expected one of {NEW_CARS}")


def production_charge(setup: Setup, car: str, bought: int, retired: int) -> float:
    """Production emissions charged to the horizon for a car held in [bought, retired).

    Full M if scrapped inside the horizon; M * held / L if still in service at the horizon
    end. Under option (b) only cars bought after T reach the second case, so (b) applies
    option (a)'s proportional rule to them.
    """
    held = retired - bought
    if held < 1 or held > setup.service_life:
        raise ValueError(f"{car} bought {bought} held {held} years; must be 1..{setup.service_life}")
    m = production(setup, car, bought)
    if retired <= setup.end:
        return m  # scrapped inside the horizon: full production burden
    return m * held / setup.service_life  # in service at the horizon end


@lru_cache(maxsize=None)
def _use(setup: Setup, car: str, start: int, stop: int, bought: int | None) -> float:
    return sum(km(setup, t, bought) * g_per_km(setup, car, t, bought) for t in range(start, stop))


# ---------------------------------------------------------------------------
# Pathways
# ---------------------------------------------------------------------------

Plan = tuple[tuple[int, str], ...]


@dataclass(frozen=True)
class Pathway:
    plan: Plan
    years: np.ndarray
    cars: tuple[str, ...]  # car in use each year
    km: np.ndarray
    use: np.ndarray  # use-phase g per year
    production: np.ndarray  # production charge booked in purchase year

    @property
    def total(self) -> float:
        return float(self.use.sum() + self.production.sum())


def _check_plan(setup: Setup, plan) -> Plan:
    plan = tuple((int(y), c) for y, c in plan)
    years = [y for y, _ in plan]
    if years != sorted(set(years)):
        raise ValueError(f"Purchase years must be strictly increasing: {years}")
    if years and (years[0] < T0 or years[-1] > setup.end):
        raise ValueError(f"Purchase years must lie in {T0}..{setup.end}")
    first = years[0] if years else setup.end + 1
    if first > setup.incumbent_retirement:
        raise ValueError(
            f"Incumbent (age {setup.incumbent_age} in {T0}) must be replaced by "
            f"{setup.incumbent_retirement} (max age L = {setup.service_life})"
        )
    for _, c in plan:
        if c not in NEW_CARS:
            raise ValueError(f"Unknown new car type {c!r}")
    return plan


def pathway(setup: Setup, plan=()) -> Pathway:
    """Year-by-year emissions of a plan [(year, car type), ...] over the horizon."""
    plan = _check_plan(setup, plan)
    years = setup.years
    idx = {int(t): i for i, t in enumerate(years)}
    kms, use, prod = np.zeros(len(years)), np.zeros(len(years)), np.zeros(len(years))
    cars = [INCUMBENT] * len(years)

    bounds = [y for y, _ in plan] + [setup.end + 1]
    segments = [(INCUMBENT, None, T0, bounds[0])]
    segments += [(c, y, y, nxt) for (y, c), nxt in zip(plan, bounds[1:])]
    for car, bought, start, stop in segments:
        for t in range(start, stop):
            i = idx[t]
            kms[i] = km(setup, t, bought)
            use[i] = kms[i] * g_per_km(setup, car, t, bought)
            cars[i] = car
        if bought is not None:
            prod[idx[bought]] = production_charge(setup, car, bought, stop)
    return Pathway(plan, years, tuple(cars), kms, use, prod)


def plan_total(setup: Setup, plan) -> float:
    return pathway(setup, plan).total


def successor(setup: Setup) -> str:
    """New car of the incumbent's powertrain, used in the "keep" baseline."""
    return INCUMBENTS[setup.incumbent]["powertrain"]  # "gasoline", "hybrid" or "diesel"


def like_for_like_plan(setup: Setup, car: str, s: int | None) -> Plan:
    """Replace with `car` in year s, then `car` again every L years within the horizon.

    s = None is the keep baseline: the incumbent retires at age L and is followed by
    successor(setup), like-for-like every L years (`car` is ignored).
    """
    if s is None:
        s, car = setup.incumbent_retirement, successor(setup)
        if s > setup.end:
            return ()
    return tuple((y, car) for y in range(s, setup.end + 1, setup.service_life))


def emissions(setup: Setup, car: str, s: int | None) -> float:
    """E_p(s): total over the horizon for replacing with `car` in year s (None = keep baseline)."""
    return plan_total(setup, like_for_like_plan(setup, car, s))


def best_replacement_year(setup: Setup, car: str, candidates=None):
    """Argmin of E_p(s) over s (default: every feasible year) and None (keep baseline).

    Returns (s*, {s: E}). Use in_near_term(s*) to check the 2026-2030 window.
    """
    if candidates is None:
        candidates = setup.replacement_years
    totals = {s: emissions(setup, car, s) for s in candidates}
    totals[None] = emissions(setup, car, None)
    best = min(totals, key=totals.get)
    return best, totals


# ---------------------------------------------------------------------------
# Payback (horizon-free)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Payback:
    """Carbon payback of an early replacement.

    paid_back is True only if payback comes within the incumbent's remaining life.
    raw_years / raw_km are the secondary output: the payback ignoring that limit (None if
    never within the new car's service life L).
    """

    raw_years: float | None
    raw_km: float | None
    remaining_years: int  # years the incumbent had left at s (retires at age L)

    @property
    def paid_back(self) -> bool:
        return self.raw_years is not None and self.raw_years <= self.remaining_years

    @property
    def years(self) -> float | None:
        return self.raw_years if self.paid_back else None

    @property
    def km(self) -> float | None:
        return self.raw_km if self.paid_back else None

    def __str__(self) -> str:
        if self.paid_back:
            return f"{self.raw_years:.1f} years ({self.raw_km:,.0f} km)"
        needs = "never" if self.raw_years is None else f"needs {self.raw_years:.1f} years"
        return f"no payback ({needs}; car retires in {self.remaining_years})"


def payback(setup: Setup, car: str, s: int) -> Payback:
    """Carbon payback of replacing the incumbent with `car` in year s.

    Full production emissions M are recovered by per-km savings d_t (e_I - e_new,t),
    year by year from s, against continuing to drive the incumbent. Payback counts only
    within the incumbent's remaining life (it retires at age L); beyond that the raw
    figure is kept as a secondary output.
    """
    remaining = setup.incumbent_retirement - s
    if remaining < 1:
        raise ValueError(f"Incumbent retires in {setup.incumbent_retirement}; s = {s} is too late")
    target = production(setup, car, s)
    if target <= 0:
        return Payback(0.0, 0.0, remaining)
    cum_saving = cum_km = 0.0
    for n, t in enumerate(range(s, s + setup.service_life)):
        d = km(setup, t, s)
        saving = d * (g_per_km(setup, INCUMBENT, t) - g_per_km(setup, car, t, s))
        if saving > 0 and cum_saving + saving >= target:
            frac = (target - cum_saving) / saving
            return Payback(n + frac, cum_km + frac * d, remaining)
        cum_saving += saving
        cum_km += d
    return Payback(None, None, remaining)


# ---------------------------------------------------------------------------
# Dynamic program
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Optimum:
    total: float
    plan: Plan

    @property
    def first_replacement(self) -> int | None:
        return self.plan[0][0] if self.plan else None

    @property
    def in_near_term(self) -> bool:
        return in_near_term(self.first_replacement)


def optimal_plan(setup: Setup, choices=("ev_cn", "ev_th", "hybrid"), first_years=None) -> Optimum:
    """Kim et al. (2003) dynamic program over replacement timing and car type.

    choices: new car types allowed at every purchase.
    first_years: years in which the incumbent may be replaced (default: every feasible
    year). Re-replacements may happen in any year of the horizon.
    """
    end, L = setup.end, setup.service_life
    f: dict[int, tuple[float, Plan]] = {end + 1: (0.0, ())}
    for i in range(end, T0 - 1, -1):
        best = (np.inf, ())
        for k in choices:
            for x in range(1, min(L, end + 1 - i) + 1):
                u = production_charge(setup, k, i, i + x) + _use(setup, k, i, i + x, i)
                total = u + f[i + x][0]
                if total < best[0]:
                    best = (total, ((i, k),) + f[i + x][1])
        f[i] = best

    # First stage: incumbent (sunk production) until its replacement in year s.
    feasible = set(setup.replacement_years)
    years = feasible if first_years is None else feasible & set(first_years)
    best = Optimum(np.inf, ())
    if setup.incumbent_retirement > end:  # keeping it to the horizon end is allowed
        best = Optimum(_use(setup, INCUMBENT, T0, end + 1, None), ())
    for s in sorted(years):
        total = _use(setup, INCUMBENT, T0, s, None) + f[s][0]
        if total < best.total:
            best = Optimum(total, f[s][1])
    if not np.isfinite(best.total):
        raise ValueError("No feasible plan: check first_years against the incumbent's retirement")
    return best
