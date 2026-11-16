"""Per-km and production emissions by car, and annual driving by age.

All emissions are in grams CO2e; distances in km; consumption per km.

Driving (P57)
    The register formula m(a) = 20,991.61 - 685.22 a is the year-on-year difference of the
    cumulative curve C(x) = -342.61 x^2 + 20,649 x, so m(a) = C(a) - C(a-1) is the km driven
    in the car's a-th year of life. A car with `age` completed years at the start of a year
    therefore drives m(age + 1) that year. Floored at 0 km, with a warning (the linear
    curve is extrapolated there).

Incumbents (P23, P24, P25, P60, P61, P62; gap cases P58)
    g/km = (P23 + P24) * fuel use [L/km] * (1 + gap) * (1 - gain)^(model_year - t0).
    The gap is applied by the car's tag in scenarios.INCUMBENTS: ECO Sticker figures always,
    the fleet average only with gap_sensitivity=True, the illustrative older car never.
    Fuel economy is constant with age (Kim et al. 2003). New cars of every type get the
    same P67 gain.

Dolphin (P03/P04/P06; grids)
    g/km in year t = eta * g_TH(t), with eta = eta_case * (1 - gain)^(model_year - t0).
    eta is constant over a car's life; no degradation.

Production
    M0 = P08 + P01 * battery factor (P09 central; P64 range). P10 is a cross-check only.
    M_CN(s) = M0 * [(1 - alpha) + alpha * g_CN(s) / P16]
    M_TH(s) = M0 * [(1 - alpha) + alpha * g_TH(s) / P16] + delta_other
    P16 (China 2024) is the grid vintage M0 represents, fixed across China scenarios.
    alpha (P69) and delta_other (P70, grams) are threshold parameters and broadcast, so
    passing alpha[:, None] and delta[None, :] returns a threshold map.
    P15 (Green NCAP) is a fixed benchmark: never scaled by alpha or the Chinese grid.
"""

from __future__ import annotations

import warnings

import numpy as np

from thesis import grids, params
from thesis.scenarios import (
    BATTERY_FACTOR_KG_PER_KWH,
    DEFAULT_BEYOND_PATH,
    DOLPHIN_CONSUMPTION,
    FUELS,
    INCUMBENTS,
    NEW_CAR_PRODUCTION,
    T0,
)


class MileageFloorWarning(UserWarning):
    """P57 mileage hit the 0 km floor: the linear curve is being extrapolated."""


warnings.simplefilter("always", MileageFloorWarning)  # warn every time, not once


def _scalar_or_array(x):
    x = np.asarray(x)
    return float(x) if x.ndim == 0 else x


# ---------------------------------------------------------------------------
# Driving
# ---------------------------------------------------------------------------


def annual_km(age):
    """km driven in a year by a car with `age` completed years at the start of it (P57)."""
    age = np.asarray(age, dtype=float)
    if np.any(age < 0):
        raise ValueError("age must be >= 0")
    b0, b1 = params.linear_in_age("P57")
    km = b0 + b1 * (age + 1)
    floored = km < 0
    if np.any(floored):
        ages = sorted(set(np.atleast_1d(age[floored]).astype(int).tolist()))
        warnings.warn(
            f"P57 mileage floored at 0 km for age(s) {ages}: linear curve extrapolated",
            MileageFloorWarning,
            stacklevel=2,
        )
    return _scalar_or_array(np.maximum(km, 0.0))


# ---------------------------------------------------------------------------
# Fuel cars
# ---------------------------------------------------------------------------


def model_year_factor(model_year, gain: float = 0.0, base_year: int = T0):
    """Use-phase energy factor (1 - gain)^(model_year - base_year) for new cars (P67)."""
    return _scalar_or_array((1.0 - gain) ** (np.asarray(model_year, dtype=float) - base_year))


def fuel_wtw_g_per_L(fuel: str = "e20") -> float:
    """Well-to-wheel fuel factor, g/L: fossil-only combustion + upstream (scenarios.FUELS).

    e20: P23 + P24 (gasohol E20). b7: P75 + P76 (diesel B7).
    """
    comb, up = FUELS[fuel]
    return params.get(comb) + params.get(up)


def fuel_use_L_per_km(car: str) -> float:
    """Fuel use at face value for an incumbent name (see scenarios.INCUMBENTS) or register ID."""
    pid = INCUMBENTS[car]["id"] if car in INCUMBENTS else car
    v, u = params.get(pid), params.unit(pid)
    if u == "km/L":
        return 1.0 / v
    if u == "L/km":
        return v
    raise ValueError(f"{pid} has unit {u!r}; expected km/L or L/km")


def applied_gap(car: str, gap: float, gap_sensitivity: bool = False) -> float:
    """The real-world gap that actually applies to `car`, given its basis tag."""
    basis = INCUMBENTS[car]["basis"]
    if basis == "eco_sticker":
        return gap
    if basis == "unclear":
        return gap if gap_sensitivity else 0.0
    return 0.0  # illustrative: never


def fuel_car_g_per_km(
    car: str,
    gap: float = 0.0,
    gap_sensitivity: bool = False,
    model_year=T0,
    gain: float = 0.0,
):
    """Well-to-wheel g/km of a gasoline, hybrid, or diesel car (name in scenarios.INCUMBENTS).

    gap: the scenario's real-world gap (P58 case); applied according to the car's tag.
    For an existing incumbent leave model_year/gain at their defaults (fuel economy
    constant with age); for a new car of model year y pass model_year=y and the P67 gain.
    """
    g = applied_gap(car, gap, gap_sensitivity)
    fuel = INCUMBENTS[car]["fuel"] if car in INCUMBENTS else "e20"
    return fuel_wtw_g_per_L(fuel) * fuel_use_L_per_km(car) * (1.0 + g) * model_year_factor(
        model_year, gain
    )


# ---------------------------------------------------------------------------
# Dolphin use phase
# ---------------------------------------------------------------------------


def dolphin_kwh_per_km(case: str = "base", model_year=T0, gain: float = 0.0):
    """Dolphin consumption (grid-to-wheel, incl. charging losses), kWh/km."""
    return params.get(DOLPHIN_CONSUMPTION[case]) * model_year_factor(model_year, gain)


def dolphin_g_per_km(
    year,
    thai_scenario: str = "main",
    case: str = "base",
    model_year=T0,
    gain: float = 0.0,
    beyond=DEFAULT_BEYOND_PATH,
    anchor_id: str | None = None,
):
    """Dolphin charging emissions in `year` on the Thai grid, g/km."""
    g = grids.intensity("Thailand", thai_scenario, year, beyond=beyond, anchor_id=anchor_id)
    return _scalar_or_array(dolphin_kwh_per_km(case, model_year, gain) * np.asarray(g))


def break_even_grid(
    car: str,
    gap: float = 0.0,
    gap_sensitivity: bool = False,
    case: str = "base",
) -> float:
    """Grid intensity (g CO2e/kWh) at which the Dolphin's per-km emissions equal `car`'s.

    Above it, replacing `car` with a Dolphin saves nothing per km, so production
    emissions are never recovered. The grid-side counterpart of the P59 break-even gap.
    """
    return fuel_car_g_per_km(car, gap, gap_sensitivity) / dolphin_kwh_per_km(case)


# ---------------------------------------------------------------------------
# Production
# ---------------------------------------------------------------------------


def battery_factor_g_per_kWh(case: str | float = "central") -> float:
    """Battery production factor: a P64 case name, or a number already in g/kWh."""
    if not isinstance(case, str):
        return float(case)
    v = BATTERY_FACTOR_KG_PER_KWH[case]
    if isinstance(v, str):
        return params.get(v)  # central case is P09 itself
    return params.param("P64").convert(v)  # kg/kWh -> g/kWh via the register's unit


def m0_icct(battery_factor: str | float = "central") -> float:
    """ICCT production benchmark M0 = P08 + P01 * battery factor, g CO2e."""
    return params.get("P08") + params.get("P01") * battery_factor_g_per_kWh(battery_factor)


def m0_green_ncap() -> float:
    """Green NCAP production benchmark (P15), g CO2e. Fixed; never scaled."""
    return params.get("P15")


def _check_alpha(alpha):
    a = np.asarray(alpha, dtype=float)
    if np.any((a < 0) | (a > 1)):
        raise ValueError("alpha must be in [0, 1]")
    return a


def _production_grid_base() -> float:
    """P16, China 2024: the grid vintage M0 represents (same in every China scenario)."""
    return grids.anchor("China")


def production_cn(
    s,
    alpha,
    china_scenario: str = "reference",
    battery_factor: str | float = "central",
    beyond=DEFAULT_BEYOND_PATH,
):
    """China-built Dolphin production emissions for purchase year s, g CO2e."""
    a = _check_alpha(alpha)
    g_cn = grids.intensity("China", china_scenario, s, beyond=beyond)
    ratio = np.asarray(g_cn) / _production_grid_base()
    return _scalar_or_array(m0_icct(battery_factor) * ((1 - a) + a * ratio))


def production_th(
    s,
    alpha,
    delta_other,
    thai_scenario: str = "main",
    battery_factor: str | float = "central",
    beyond=DEFAULT_BEYOND_PATH,
):
    """Thai-built Dolphin production emissions for purchase year s, g CO2e.

    delta_other is in grams (params.sweep("P70") already returns grams).
    """
    a = _check_alpha(alpha)
    g_th = np.asarray(grids.intensity("Thailand", thai_scenario, s, beyond=beyond))
    ratio = g_th / _production_grid_base()
    return _scalar_or_array(
        m0_icct(battery_factor) * ((1 - a) + a * ratio) + np.asarray(delta_other, dtype=float)
    )


def production_new_fuel_car(kind: str) -> float:
    """Production emissions of a new gasoline, hybrid, or diesel car, g CO2e.

    Diesel uses P47 as a placeholder (scenarios.NEW_CAR_PRODUCTION)."""
    return params.get(NEW_CAR_PRODUCTION[kind])
