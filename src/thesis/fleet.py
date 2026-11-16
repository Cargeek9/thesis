"""Fleet survival curve, age-structure rebuild and calibration, and the fixed-size fleet
stock model (private cars, DLT รย.1).

Survival (logistic in age)
    S(a) = 1 - 1 / (1 + exp(-beta (a - L))), rescaled so S(0) = 1, for a = 0..MAX_AGE
    (60); S(a) = 0 beyond. Annual survival s(a) = S(a) / S(a-1).
    S(a) is the share of a cohort sold in year y still registered at the end of year
    y + a (a = completed years of age at year end, the DLT snapshot convention).

Rebuild (calibration method; scripts/calibrate_survival.py)
    1989: spread the 1989 stock over ages in proportion to S(a) (steady-state assumption).
    Each later year: age every cohort by s(a); new cars = registered total - survivors.
    If survivors exceed the total (2004), new cars = 0 and survivors are scaled down
    proportionally to the total. L and beta are fit by least squares on the age-band
    shares (14 bands, unspecified excluded) of every DLT snapshot (2020-2025).

Fleet stock model
    Fixed fleet size N (end-2025 รย.1 stock) in every year; no growth. Starting fleet:
    the 2025 snapshot by age, with the 11-15, 16-20 and >20 bands split into single ages
    by the rebuilt 2025 distribution. Each year:
        stock(y, a, k) = stock(y-1, a-1, k) * s(a)
        retirements(y) = cars lost (including every car past MAX_AGE)
        sales(y)       = retirements(y), split across types by the planner's mix
    Cohorts keep their type; their model year is y - a.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from thesis import dlt_data, params
from thesis.scenarios import FLEET_SIZE_ID, SURVIVAL_CASES, T0

MAX_AGE = int(params.get("P80"))  # maximum vehicle age, years (P80)
OUTPUTS_DIR = Path(__file__).resolve().parents[2] / "outputs"
BASE_YEAR = T0 - 1  # 2025: the starting-fleet snapshot


# ---------------------------------------------------------------------------
# Survival curve
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Survival:
    """Cumulative survival S(0..MAX_AGE) as a tuple (hashable, so setups can be cached)."""

    S: tuple[float, ...]
    label: str = ""

    def __post_init__(self):
        S = np.asarray(self.S)
        if S.ndim != 1 or len(S) < 1 or not np.isclose(S[0], 1.0):
            raise ValueError("S must be 1-D with S(0) = 1")
        if np.any(np.diff(S) > 1e-12) or np.any(S < 0):
            raise ValueError("S must be non-increasing and >= 0")

    @property
    def max_age(self) -> int:
        return len(self.S) - 1

    @property
    def cumulative(self) -> np.ndarray:
        return np.asarray(self.S, dtype=float)

    @property
    def annual(self) -> np.ndarray:
        """s(a) = S(a) / S(a-1) for a = 1..max_age (index 0 is s(1)); 0 where S(a-1) = 0."""
        S = self.cumulative
        with np.errstate(invalid="ignore", divide="ignore"):
            s = np.where(S[:-1] > 0, S[1:] / S[:-1], 0.0)
        return s

    def steady_state(self, n: float = 1.0) -> np.ndarray:
        """Age distribution of a constant-size fleet with constant sales: proportional to S."""
        S = self.cumulative
        return n * S / S.sum()

    def mean_life(self) -> float:
        """Mean years in service: sum of S(a) (a car counted in each year-end it survives)."""
        return float(self.cumulative.sum())


def logistic_S(L: float, beta: float, max_age: int = MAX_AGE) -> np.ndarray:
    a = np.arange(max_age + 1, dtype=float)
    raw = 1.0 / (1.0 + np.exp(beta * (a - L)))  # = 1 - 1/(1 + exp(-beta (a - L)))
    return raw / raw[0]


def logistic(L: float, beta: float, max_age: int = MAX_AGE) -> Survival:
    return Survival(tuple(logistic_S(L, beta, max_age)), f"logistic(L={L:.3g}, beta={beta:.3g})")


def fixed_life(L: int, max_age: int = MAX_AGE) -> Survival:
    """Every car is registered at year ends 0..L-1 and retires in its L-th year after sale,
    i.e. drives exactly L calendar years (ages 0..L-1). For accounting checks."""
    S = (np.arange(max_age + 1) < L).astype(float)
    return Survival(tuple(S), f"fixed_life({L})")


# ---------------------------------------------------------------------------
# Survival parameters (register)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=None)
def survival_case(case: str = "fitted") -> Survival:
    """Logistic survival curve for a named case in scenarios.SURVIVAL_CASES (register IDs)."""
    spec = SURVIVAL_CASES[case]
    return logistic(params.get(spec["L"]), params.get(spec["beta"]))


# ---------------------------------------------------------------------------
# Age-structure rebuild and calibration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Rebuild:
    ages: dict[int, np.ndarray]  # year -> stock by single age 0..max_age at year end
    new: pd.Series  # rebuilt new cars per year
    scaled_years: tuple[int, ...]  # years where survivors exceeded the total

    def distribution(self, year: int) -> np.ndarray:
        x = self.ages[year]
        return x / x.sum()

    def mean_age(self, year: int) -> float:
        d = self.distribution(year)
        return float((np.arange(len(d)) * d).sum())


def rebuild(stock: pd.Series, survival: Survival) -> Rebuild:
    """Rebuild single-age year-end stock from yearly totals (see module docstring)."""
    stock = stock.sort_index()
    years = stock.index.to_list()
    s = survival.annual
    x = survival.steady_state(float(stock.iloc[0]))  # first year: steady state
    ages, new, scaled = {years[0]: x}, {years[0]: np.nan}, []
    for y in years[1:]:
        surv = np.zeros_like(x)
        surv[1:] = x[:-1] * s  # cars past max_age drop out
        total = float(stock.loc[y])
        n_new = total - surv.sum()
        if n_new < 0:
            surv *= total / surv.sum()
            n_new = 0.0
            scaled.append(int(y))
        surv[0] = n_new
        x = surv
        ages[int(y)] = x
        new[int(y)] = n_new
    return Rebuild(ages, pd.Series(new, name="new").rename_axis("year"), tuple(scaled))


def band_shares_from_ages(x: np.ndarray) -> np.ndarray:
    """Aggregate single-age counts into the 14 DLT bands, as shares."""
    out = []
    for _, lo, hi in dlt_data.AGE_BANDS:
        out.append(x[lo:(len(x) if hi is None else hi + 1)].sum())
    out = np.asarray(out)
    return out / out.sum()


def observed_band_shares(bands_wide: pd.DataFrame | None = None) -> pd.DataFrame:
    """Observed shares by year over the 14 bands (unspecified excluded)."""
    w = dlt_data.age_bands_wide() if bands_wide is None else bands_wide
    w = w[list(dlt_data.BAND_LABELS)].astype(float)
    return w.div(w.sum(axis=1), axis=0)


def predicted_band_shares(stock: pd.Series, L: float, beta: float, years) -> pd.DataFrame:
    rb = rebuild(stock, logistic(L, beta))
    return pd.DataFrame(
        [band_shares_from_ages(rb.ages[y]) for y in years],
        index=pd.Index(list(years), name="year"),
        columns=list(dlt_data.BAND_LABELS),
    )


@dataclass(frozen=True)
class Fit:
    L: float
    beta: float
    rss: float
    rmse: float
    n_obs: int
    success: bool


def fit_survival(
    stock: pd.Series,
    observed: pd.DataFrame,
    x0: tuple[float, float] = (25.0, 0.3),
    bounds: tuple[tuple[float, float], tuple[float, float]] = ((5.0, 0.01), (60.0, 3.0)),
) -> Fit:
    """Least squares on band shares: min over (L, beta) of sum (pred - obs)^2 over all
    snapshot years and the 14 bands."""
    from scipy.optimize import least_squares

    years = observed.index.to_list()
    obs = observed[list(dlt_data.BAND_LABELS)].to_numpy()

    def resid(theta):
        return (predicted_band_shares(stock, theta[0], theta[1], years).to_numpy() - obs).ravel()

    res = least_squares(resid, x0=np.asarray(x0), bounds=bounds, x_scale=(10.0, 0.1), xtol=1e-12, ftol=1e-14)
    rss = float((res.fun**2).sum())
    return Fit(float(res.x[0]), float(res.x[1]), rss, float(np.sqrt(rss / res.fun.size)), res.fun.size, bool(res.success))


# ---------------------------------------------------------------------------
# Starting fleet
# ---------------------------------------------------------------------------


def fleet_size() -> int:
    """N (P74): end-2025 in-scope stock (รย.1 excluding diesel), fixed in every model year.

    tests/test_fleet.py checks it equals the total of starting_fleet_by_type."""
    return int(params.get(FLEET_SIZE_ID))


def starting_fleet(survival: Survival, year: int = BASE_YEAR) -> np.ndarray:
    """End-of-`year` stock by single age 0..max_age: the DLT snapshot, with the 11-15,
    16-20 and >20 bands (and any unspecified cars, pro rata) split by the rebuilt
    distribution for that year under `survival`."""
    rb = rebuild(dlt_data.stock_for_rebuild().loc[:year], survival)
    shape = rb.ages[year]
    snap = dlt_data.age_bands_wide().loc[year]
    x = np.zeros(survival.max_age + 1)
    for label, lo, hi in dlt_data.AGE_BANDS:
        hi = survival.max_age if hi is None else hi
        w = shape[lo : hi + 1]
        x[lo : hi + 1] = snap[label] * (w / w.sum() if w.sum() > 0 else np.full(len(w), 1 / len(w)))
    if snap[dlt_data.UNSPECIFIED]:
        x *= snap.sum() / x.sum()
    return x


def starting_fleet_by_type(survival: Survival, year: int = BASE_YEAR) -> dict[str, np.ndarray]:
    """End-of-`year` in-scope stock by fuel type (dlt_data.FUEL_TYPES) and single age.

    The allocation runs over all fuel types, diesel included, and the diesel cars are then
    dropped (small-car scope), so the result totals P74:
    Recent ages: age a = year - r for each registration year r with a fuel_newreg file;
    that age's car count (starting_fleet, all private cars) is split by year r's
    registration fuel mix. Older ages: each type's remaining cars (fuel_stock total -
    its recent-age cars) are spread over the older ages in proportion to each age's car
    count, so every older age has the same mix. If only the base-year file exists, it
    covers age 0 only and ages 1-4 use the residual split (warned).
    """
    ages = starting_fleet(survival, year)
    totals = dlt_data.by_fuel_type(dlt_data.fuel_stock(), include_excluded=True)
    if not np.isclose(totals.sum(), ages.sum()):
        raise ValueError(f"Fuel stock total {totals.sum():,.0f} != age snapshot {ages.sum():,.0f}")
    reg_years = [r for r in dlt_data.fuel_newreg_years() if r <= year]
    if not reg_years or max(reg_years) != year:
        raise FileNotFoundError(f"No fuel_newreg_{year}.xls: cannot split age 0 by fuel")
    recent = sorted(year - r for r in reg_years)
    if recent != list(range(len(recent))):
        raise ValueError(f"fuel_newreg years {reg_years} are not consecutive back from {year}")
    if len(recent) == 1:
        warnings.warn(
            f"Only fuel_newreg_{year} exists: ages 1-4 use the residual (older-car) fuel split",
            stacklevel=2,
        )
    out = {k: np.zeros_like(ages) for k in dlt_data.ALL_FUEL_TYPES}
    for a in recent:
        mix = dlt_data.fuel_mix(dlt_data.fuel_newreg(year - a), include_excluded=True)
        for k in dlt_data.ALL_FUEL_TYPES:
            out[k][a] = ages[a] * mix[k]
    old = np.arange(len(ages)) > max(recent)
    weights = ages * old / (ages * old).sum()
    for k in dlt_data.ALL_FUEL_TYPES:
        resid = totals[k] - out[k].sum()
        if resid < 0:
            raise ValueError(f"{k}: recent registrations exceed the {year} stock by {-resid:,.0f}")
        out[k] = out[k] + resid * weights
    return {k: out[k] for k in dlt_data.FUEL_TYPES}  # diesel dropped


# ---------------------------------------------------------------------------
# Stock model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FleetStock:
    """Result of simulate(): end-of-year stock by type, plus sales and retirements."""

    stock: dict[str, pd.DataFrame]  # type -> year x age
    sales: pd.DataFrame  # year x type
    retirements: pd.Series  # year

    @property
    def years(self) -> list[int]:
        return self.sales.index.to_list()

    def total_stock(self) -> pd.Series:
        return sum(df.sum(axis=1) for df in self.stock.values())

    def retirements_table(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "retirements": self.retirements,
                "share_of_fleet": self.retirements / self.total_stock(),  # fleet size fixed
                "new_sales": self.sales.sum(axis=1),
            }
        )


def simulate(
    start: dict[str, np.ndarray],
    survival: Survival,
    years,
    mix,
    types,
) -> FleetStock:
    """Run the fixed-size stock model.

    start: type -> stock by age at the end of the year before years[0].
    mix: callable year -> {type: share}, shares summing to 1 (the planner's choice).
    types: every type that can appear (start types and new types).
    """
    years = list(years)
    s = survival.annual
    A = survival.max_age + 1
    cur = {k: np.zeros(A) for k in types}
    for k, v in start.items():
        v = np.asarray(v, dtype=float)
        cur[k][: min(A, len(v))] = v[:A]
        if len(v) > A and v[A:].sum() > 0:
            raise ValueError("starting fleet has cars older than the survival curve's max age")
    out = {k: np.zeros((len(years), A)) for k in types}
    sales = np.zeros((len(years), len(types)))
    retire = np.zeros(len(years))
    for i, y in enumerate(years):
        before = sum(v.sum() for v in cur.values())
        nxt = {}
        for k in types:
            v = np.zeros(A)
            v[1:] = cur[k][:-1] * s
            nxt[k] = v
        r = before - sum(v.sum() for v in nxt.values())
        shares = mix(y)
        tot_share = sum(shares.values())
        if not np.isclose(tot_share, 1.0):
            raise ValueError(f"mix shares in {y} sum to {tot_share}, not 1")
        for j, k in enumerate(types):
            sh = shares.get(k, 0.0)
            if sh < 0:
                raise ValueError("mix shares must be >= 0")
            nxt[k][0] = r * sh
            sales[i, j] = r * sh
        unknown = set(shares) - set(types)
        if unknown:
            raise ValueError(f"mix has unknown types {unknown}")
        retire[i] = r
        cur = nxt
        for k in types:
            out[k][i] = cur[k]
    idx = pd.Index(years, name="year")
    return FleetStock(
        {k: pd.DataFrame(out[k], index=idx, columns=pd.RangeIndex(A, name="age")) for k in types},
        pd.DataFrame(sales, index=idx, columns=list(types)),
        pd.Series(retire, index=idx, name="retirements"),
    )
