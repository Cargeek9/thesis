"""Grid carbon intensity by country, scenario, and year.

    g(country, scenario, year) = anchor * ratio(country, scenario, year)

The anchor is P16 (China) or P19 (Thailand), in g CO2e/kWh after thesis.params
conversion. P19 is a 2022-2024 average treated as the 2025 Thai grid, since Thai path
ratios are relative to 2025 (a conservative limitation; see CLAUDE.md). Ratios come from
data/grid_paths.csv. Paths are always used as ratios,
never as absolute levels (IEA values are direct CO2; anchors are lifecycle).

Years after 2037 follow `beyond` (default: every path, Thai and Chinese, frozen at its
2037 value so the comparison is symmetric; see scenarios.BeyondPath).
Scenario "flat" gives ratio 1 in every year, i.e. the constant-grid case.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from thesis import params
from thesis.scenarios import (
    CHINA_GRID,
    DEFAULT_BEYOND_PATH,
    FLAT,
    GRID_FREEZE_YEAR,
    THAI_GRID,
    BeyondPath,
)

GRID_PATHS_PATH = params.DATA_DIR / "grid_paths.csv"

ANCHORS = {"China": "P16", "Thailand": "P19"}
_ALIASES = {"China": CHINA_GRID, "Thailand": THAI_GRID}


def resolve(country: str, scenario: str) -> str:
    """Map a friendly name ("main", "reference", ...) to its csv scenario key."""
    return _ALIASES.get(country, {}).get(scenario, scenario)


class GridError(KeyError, ValueError):
    pass


@lru_cache(maxsize=None)
def load_paths(path: str | Path = GRID_PATHS_PATH) -> pd.DataFrame:
    """Read and validate grid_paths.csv. Cached."""
    df = pd.read_csv(path)
    df["year"] = df["year"].astype(int)
    df["base_year"] = df["base_year"].astype(int)

    for (country, scen), g in df.groupby(["country", "scenario"]):
        years = g["year"].sort_values().to_numpy()
        if not np.array_equal(years, np.arange(years[0], years[-1] + 1)):
            raise ValueError(f"{country}/{scen}: years are not contiguous")
        for col in ("anchor_id", "base_year"):
            if g[col].nunique() != 1:
                raise ValueError(f"{country}/{scen}: more than one {col}")
        if g["anchor_id"].iloc[0] != ANCHORS.get(country):
            raise ValueError(f"{country}/{scen}: anchor {g['anchor_id'].iloc[0]} != {ANCHORS.get(country)}")
        base = g.loc[g["year"] == g["base_year"], "ratio"]
        if len(base) != 1 or not np.isclose(base.iloc[0], 1.0):
            raise ValueError(f"{country}/{scen}: ratio at base_year is not 1")
    return df


def scenarios(country: str) -> list[str]:
    """Scenario keys available for a country (plus "flat")."""
    df = load_paths()
    return sorted(df.loc[df["country"] == country, "scenario"].unique()) + [FLAT]


@lru_cache(maxsize=None)
def _path(country: str, scenario: str) -> pd.Series:
    df = load_paths()
    g = df[(df["country"] == country) & (df["scenario"] == scenario)]
    if g.empty:
        raise GridError(f"No grid path for {country}/{scenario}. Available: {scenarios(country)}")
    return g.set_index("year")["ratio"].sort_index()


def anchor(country: str, anchor_id: str | None = None) -> float:
    """Anchor intensity in g CO2e/kWh (P16 or P19 unless overridden, e.g. P20, P63)."""
    if anchor_id is None:
        try:
            anchor_id = ANCHORS[country]
        except KeyError:
            raise GridError(f"Unknown country {country!r}") from None
    return params.get(anchor_id)


def ratio(
    country: str,
    scenario: str,
    year,
    beyond: BeyondPath | str = DEFAULT_BEYOND_PATH,
):
    """Ratio to the anchor in `year` (int or array-like)."""
    years = np.asarray(year, dtype=int)
    scenario = resolve(country, scenario)
    if scenario == FLAT:
        anchor(country)  # validates country
        out = np.ones(years.shape, dtype=float)
        return float(out) if out.ndim == 0 else out

    s = _path(country, scenario)
    first, last = s.index[0], s.index[-1]
    if np.any(years < first):
        raise GridError(f"{country}/{scenario} starts in {first}; asked for {years.min()}")
    mode = BeyondPath(beyond)
    if mode is BeyondPath.ERROR and np.any(years > last):
        raise GridError(f"{country}/{scenario} ends in {last}; asked for {years.max()}")
    cap = min(last, GRID_FREEZE_YEAR) if mode is BeyondPath.HOLD_FLAT else last
    years = np.minimum(years, cap)  # hold flat after the cap
    out = s.reindex(years.ravel()).to_numpy().reshape(years.shape)
    return float(out) if out.ndim == 0 else out


def intensity(
    country: str,
    scenario: str,
    year,
    beyond: BeyondPath | str = DEFAULT_BEYOND_PATH,
    anchor_id: str | None = None,
):
    """Grid intensity in g CO2e/kWh for `year` (int or array-like).

    anchor_id overrides the default anchor (e.g. P20 Thai project factor, P63 marginal
    gas) for sensitivities; use with scenario="flat" to hold such a factor constant.
    """
    return anchor(country, anchor_id) * ratio(country, scenario, year, beyond)
