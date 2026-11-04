"""Load data/register.csv and look up parameters by ID (e.g. "P01").

Every model input comes from the register. On load, each numeric value is converted to
the model's canonical units:

- CO2 masses in grams: t CO2e -> g, kg CO2e/kWh -> g/kWh, t CO2/MWh -> g/kWh,
  kg CO2(e)/L -> g/L.
- Consumption per km: kWh/100 km -> kWh/km, L/100 km -> L/km.
- Percent strings ("10%") -> fractions (0.10).
- Everything else (km, km/L, kWh, years, THB, ...) is unchanged.

Register cells come in four shapes, each with its own accessor:

- single number ("60.48", "240,000", "10%")      -> get(id)
- linear formula in age ("20,991.61 - 685.22a")  -> linear_in_age(id)
- sweep range ("0 to 1, step 0.05")              -> sweep(id)
- anything else (multi-case text, blanks)        -> raw(id); put the cases in
  thesis.scenarios with a comment citing the ID.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
REGISTER_PATH = DATA_DIR / "register.csv"

# unit in register -> (multiply by, divide by, canonical unit)
_UNIT_CONVERSIONS: dict[str, tuple[float, float, str]] = {
    "t CO2e": (1e6, 1, "g CO2e"),
    "kg CO2e/kWh": (1e3, 1, "g CO2e/kWh"),
    "t CO2/MWh": (1e3, 1, "g CO2/kWh"),
    "kg CO2e/L": (1e3, 1, "g CO2e/L"),
    "kg CO2/L": (1e3, 1, "g CO2/L"),
    "kWh/100 km": (1, 100, "kWh/km"),
    "L/100 km": (1, 100, "L/km"),
}

_NUM = r"[+\-]?\d[\d,]*(?:\.\d+)?|[+\-]?\.\d+"
_NUMBER_RE = re.compile(rf"^\s*({_NUM})\s*(%?)\s*$")
_LINEAR_AGE_RE = re.compile(rf"^\s*({_NUM})\s*([+\-])\s*({_NUM})\s*a\s*$")
_SWEEP_RE = re.compile(rf"^\s*({_NUM})\s+to\s+({_NUM})\s*,\s*step\s+({_NUM})\s*$")


class ParameterError(KeyError, ValueError):
    """Unknown register ID, or a cell that does not have the requested shape."""


def _to_float(text: str) -> float:
    return float(text.replace(",", ""))


def _normalize(text: str) -> str:
    # Unicode minus and en dash -> ASCII hyphen
    return text.replace("−", "-").replace("–", "-").strip()


@dataclass(frozen=True)
class Parameter:
    id: str
    name: str
    symbol: str
    raw_value: str
    raw_unit: str
    unit: str  # canonical unit after conversion
    mul: float
    div: float
    status: str
    source_id: str
    row: dict[str, str]

    def convert(self, x):
        """Convert a value in the register's unit to the canonical unit."""
        return x * self.mul / self.div

    @property
    def value(self) -> float | None:
        """Single numeric value in canonical units, or None if the cell is not one number."""
        m = _NUMBER_RE.match(_normalize(self.raw_value))
        if not m:
            return None
        x = _to_float(m.group(1))
        if m.group(2) == "%":
            return x / 100  # percentages become fractions; no unit conversion applies
        return self.convert(x)


@lru_cache(maxsize=None)
def load_register(path: str | Path = REGISTER_PATH) -> dict[str, Parameter]:
    """Read the register into {ID: Parameter}. Cached; call load_register.cache_clear() to reload."""
    params: dict[str, Parameter] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pid = row["ID"].strip()
            if not pid:
                continue
            if pid in params:
                raise ValueError(f"Duplicate register ID {pid} in {path}")
            raw_unit = row["Unit"].strip()
            mul, div, unit = _UNIT_CONVERSIONS.get(raw_unit, (1, 1, raw_unit))
            params[pid] = Parameter(
                id=pid,
                name=row["Parameter"].strip(),
                symbol=row["Symbol"].strip(),
                raw_value=row["Value"].strip(),
                raw_unit=raw_unit,
                unit=unit,
                mul=mul,
                div=div,
                status=row["Status"].strip(),
                source_id=row["Source ID"].strip(),
                row=dict(row),
            )
    return params


def param(pid: str) -> Parameter:
    """Full register entry for an ID."""
    try:
        return load_register()[pid]
    except KeyError:
        raise ParameterError(f"No register entry {pid!r}") from None


def raw(pid: str) -> str:
    """The register's Value cell, unparsed."""
    return param(pid).raw_value


def unit(pid: str) -> str:
    """Canonical unit of get(pid)."""
    return param(pid).unit


def get(pid: str) -> float:
    """Single numeric value in canonical units (grams for CO2, per km for consumption)."""
    p = param(pid)
    v = p.value
    if v is None:
        raise ParameterError(
            f"{pid} ({p.name}) is not a single number: {p.raw_value!r}. "
            "Use linear_in_age(), sweep(), or a case in thesis.scenarios."
        )
    return v


def linear_in_age(pid: str) -> tuple[float, float]:
    """(intercept, slope) of a register formula 'b0 - b1 a', e.g. P57 mileage by age.

    Returned as f(a) = intercept + slope * a, in canonical units.
    """
    p = param(pid)
    m = _LINEAR_AGE_RE.match(_normalize(p.raw_value))
    if not m:
        raise ParameterError(f"{pid} is not a linear formula in age: {p.raw_value!r}")
    intercept = _to_float(m.group(1))
    slope = _to_float(m.group(3)) * (-1 if m.group(2) == "-" else 1)
    return p.convert(intercept), p.convert(slope)


def sweep(pid: str) -> np.ndarray:
    """Grid of values for a register range 'lo to hi, step s' (e.g. P69, P70), canonical units."""
    p = param(pid)
    m = _SWEEP_RE.match(_normalize(p.raw_value))
    if not m:
        raise ParameterError(f"{pid} is not a sweep range: {p.raw_value!r}")
    lo, hi, step = (_to_float(g) for g in m.groups())
    if step <= 0 or hi < lo:
        raise ParameterError(f"{pid} has an invalid range: {p.raw_value!r}")
    n = round((hi - lo) / step) + 1
    # Round away float noise from linspace so values like 0.35 compare cleanly
    grid = np.round(np.linspace(lo, hi, n), 10)
    return p.convert(grid)
