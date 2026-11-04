"""Aggregate model: lifetime emissions of new cars, the EV-hybrid crossover, and the fleet.

Lifetime emissions of a new car of type k bought in year t (model year t):

    Lambda_k(t) = M_k(t) + sum_{a=0}^{L-1} m(a) * e_k(t + a; model year t)

- k in {"gasoline" (P62 eco car + P47), "hybrid" (P25 Honda City + P48), "ev" (Dolphin)}.
  The EV is China-built (M_CN) or Thai-built (M_TH, needs delta_other): setup.ev_build.
- m(a): new-car mileage by age (P57, ages 0..L-1), or flat_km (P27 cases).
- e_k: well-to-wheel g/km; fuel cars take the P58 gap (both are ECO Sticker figures); all
  types get the same P67 model-year gain; the Dolphin charges on the Thai grid.
- Grids after 2037: Thai and Chinese both frozen at 2037 (scenarios.BeyondPath).

Crossover = first t with Lambda_EV(t) < Lambda_HEV(t) (also available against gasoline).

End-of-horizon (scenarios.EndOfHorizon):
    FULL_LIFE (b)  each car counted over its full life L (the definition of Lambda).
    SPREAD (a)     only years up to T count; production charged M * (years counted) / L.
    Crossover defaults to full-life Lambda; the fleet model follows the setup's switch.

Fleet model: fixed fleet, a given number of retirements each year (input, not in the
register), each replaced by a chosen mix of new cars to minimize total emissions. The
incumbent fleet's own emissions are the same in every mix, so they drop out. With nothing
linking years, the problem separates by year and every retirement goes to the type with
the lowest Lambda: the fleet must reproduce the single-car crossover. Learning by doing
(links between years) is pending its parameters.

All emissions in grams CO2e.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from thesis import vehicles as V
from thesis.scenarios import (
    DEFAULT_BEYOND_PATH,
    DEFAULT_SERVICE_LIFE,
    EFFICIENCY_GAIN,
    REAL_WORLD_GAP,
    T0,
    T_END,
    BeyondPath,
    EndOfHorizon,
)

TYPES = ("gasoline", "hybrid", "ev")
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
    end_of_horizon: EndOfHorizon = EndOfHorizon.SPREAD  # for the fleet model
    horizon_end: int = T_END

    def __post_init__(self):
        if self.ev_build not in ("cn", "th"):
            raise ValueError("ev_build must be 'cn' or 'th'")
        if self.ev_build == "th" and self.delta_other is None:
            raise ValueError("Thai-built EV needs delta_other (P70, grams)")

    @property
    def gap(self) -> float:
        return REAL_WORLD_GAP[self.gap_case]


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


def km_by_age(setup: AggSetup, age: int) -> float:
    """km driven by a new car in the year it has `age` completed years (P57 or flat)."""
    return float(setup.flat_km) if setup.flat_km is not None else V.annual_km(age)


def g_per_km(setup: AggSetup, k: str, t: int, model_year: int) -> float:
    """Use-phase g/km in calendar year t of a type-k car of the given model year."""
    if k == "ev":
        return V.dolphin_g_per_km(
            t, setup.thai_scenario, setup.consumption,
            model_year=model_year, gain=setup.efficiency_gain, beyond=setup.beyond,
        )
    if k in _FUEL_CAR_MODEL:
        return V.fuel_car_g_per_km(
            _FUEL_CAR_MODEL[k], setup.gap, model_year=model_year, gain=setup.efficiency_gain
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
    km: float
    years_counted: int

    @property
    def total(self) -> float:
        return self.production + self.use


@lru_cache(maxsize=None)
def lifetime(setup: AggSetup, k: str, t: int, truncate: bool = False) -> Lifetime:
    """Lambda_k(t). truncate=True applies option (a): count only years <= horizon_end and
    charge production M * (years counted) / L."""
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
# Fleet model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FleetResult:
    mix: pd.DataFrame  # cars of each type bought each year
    emissions: pd.DataFrame  # g CO2e charged to each year's purchases, by type

    @property
    def total(self) -> float:
        return float(self.emissions.to_numpy().sum())

    @property
    def first_ev_year(self) -> int | None:
        ev = self.mix["ev"]
        hit = ev[ev > 0]
        return int(hit.index[0]) if len(hit) else None


def fleet_plan(setup: AggSetup, retirements, choices=TYPES, links=None) -> FleetResult:
    """Choose the replacement mix for a fixed fleet.

    retirements: number of cars retiring each year, as a dict {year: n} or a pandas
    Series indexed by year (years within t0..T). Every retirement is replaced.
    choices: allowed new-car types.
    links: None (no links between years). Learning by doing is not implemented yet.

    Each purchase is charged its full-life Lambda under option (b), or its truncated
    Lambda under option (a), following setup.end_of_horizon.
    """
    if links is not None:
        raise NotImplementedError("Learning by doing is pending its parameters")
    r = pd.Series(retirements, dtype=float).sort_index()
    if (r < 0).any():
        raise ValueError("retirements must be >= 0")
    if r.index.min() < T0 or r.index.max() > setup.horizon_end:
        raise ValueError(f"retirement years must lie in {T0}..{setup.horizon_end}")
    truncate = EndOfHorizon(setup.end_of_horizon) is EndOfHorizon.SPREAD

    mix = pd.DataFrame(0.0, index=r.index.rename("year"), columns=list(TYPES))
    em = mix.copy()
    for t, n in r.items():
        lam = {k: lifetime(setup, k, int(t), truncate).total for k in choices}
        best = min(lam, key=lam.get)  # no links: separable by year
        mix.loc[t, best] = n
        em.loc[t, best] = n * lam[best]
    return FleetResult(mix, em)
