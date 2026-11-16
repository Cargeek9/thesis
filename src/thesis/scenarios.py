"""Scenario cases and build switches.

Holds (1) named cases for register cells that contain text rather than one number, each
citing its register ID, and (2) switches for open decisions. Numbers that exist in the
register are NOT repeated here; this file only names cases and points at IDs.
"""

from __future__ import annotations

from enum import Enum

# ---------------------------------------------------------------------------
# Grid scenarios: friendly names -> scenario keys in data/grid_paths.csv
# ---------------------------------------------------------------------------

# Thailand (anchor P19). Main case: VRE Plus variant meeting EGAT targets (P54).
THAI_GRID = {
    "main": "iea_egat_vre_plus_co2",  # P54 (main case)
    "base": "iea_egat_base",  # P21 (sensitivity)
    "vre_plus": "iea_egat_vre_plus",  # P22 (sensitivity)
    "vre_plus_bess": "iea_egat_vre_plus_bess",  # P55 (sensitivity; excludes storage discharge)
}

# China (anchor P16).
CHINA_GRID = {
    "reference": "iea_stated_policies",  # P65 reference: IEA Stated Policies
    "slow": "iea_current_policies",  # P65 slow: IEA Current Policies
    "fast": "pathway_1p5C",  # P65 fast: 1.5C pathway (bound, not forecast)
    "policy_floor": "policy_floor",  # P17 extra-conservative sensitivity
}

# Special scenario understood by thesis.grids: ratio = 1 in every year (anchor held flat).
FLAT = "flat"


# ---------------------------------------------------------------------------
# Open-decision switches
# ---------------------------------------------------------------------------


class EndOfHorizon(str, Enum):
    """How production emissions are treated when a car outlives the horizon T.

    Pending Professor Stock. Default: SPREAD.
    """

    SPREAD = "spread"  # (a) spread production over vehicle life; count years inside horizon
    FULL_LIFE = "full_life"  # (b) extend the horizon to each car's full life


class BeyondPath(str, Enum):
    """Grid intensity after the Thai paths end (2037).

    HOLD_FLAT (default) freezes EVERY path, Thai and Chinese, at its GRID_FREEZE_YEAR value,
    so Thai-built vs China-built comparisons after 2037 are symmetric (limitation: later
    decarbonization is ignored). FULL_PATH uses each path to its own last year (China to
    2050), then holds that year. ERROR raises past a path's last year.
    """

    HOLD_FLAT = "hold_flat"
    FULL_PATH = "full_path"
    ERROR = "error"


GRID_FREEZE_YEAR = 2037  # last Thai path year (P21/P22/P54/P55); see BeyondPath


DEFAULT_END_OF_HORIZON = EndOfHorizon.SPREAD
DEFAULT_BEYOND_PATH = BeyondPath.HOLD_FLAT


# ---------------------------------------------------------------------------
# Individual-model driving and incumbent settings (Luke, 2026-11-04)
# ---------------------------------------------------------------------------

# Incumbent age in t0 (completed years) is an input. Headline examples use 10 years (the
# average Thai passenger car is over 10 years old). Maximum car age is the service life L,
# so sweeps cover 0..L-1.
DEFAULT_INCUMBENT_AGE = 10


def incumbent_age_sweep(service_life: int) -> range:
    return range(0, service_life)


class MileageRule(str, Enum):
    """Annual km after replacement (P57 mileage by age)."""

    # Base: km in every pathway follow a reference pathway that keeps the incumbent to age
    # L, then a new car whose ages reset every L years. Same driving in every pathway.
    HOUSEHOLD = "household"
    # Rebound sensitivity: after each replacement, mileage resets to the new car's age.
    REBOUND = "rebound"


DEFAULT_MILEAGE_RULE = MileageRule.HOUSEHOLD


# ---------------------------------------------------------------------------
# Cases transcribed from multi-value register cells. Values are in the REGISTER'S units;
# tests/test_scenarios.py checks each one still appears in the cited cell.
# ---------------------------------------------------------------------------

# P28: decision year t0; first-replacement years; horizon T. The first replacement may be
# in any horizon year (through T + L - 1 under end-of-horizon option b). Results report
# whether the optimum lands in the near-term window (P28 note: 2026-2030).
T0 = 2026
CANDIDATE_YEARS = range(2026, 2038)  # P28 "2026-2037" (option a)
T_END = 2037
NEAR_TERM_WINDOW = range(2026, 2031)  # P28 note "2026-2030"

# P58: real-world fuel-economy gap above ECO Sticker, applied as fuel use x (1 + gap).
REAL_WORLD_GAP = {"face_value": 0.0, "wltp_era": 0.20, "nedc_analogue": 0.39}

# P64: battery production factor, kg CO2e/kWh. Central is P09 itself (looked up, not copied).
BATTERY_FACTOR_KG_PER_KWH = {"low": 52.0, "central": "P09", "high": 173.0}

# P67: new-car use-phase efficiency improvement per model year.
EFFICIENCY_GAIN = {"base": 0.0, "sensitivity": 0.01}

# P66: vehicle service life, years. Default 20 (ICCT; Thailand's old fleet); 16 sensitivity.
SERVICE_LIFE = {"short": 16, "long": 20}
DEFAULT_SERVICE_LIFE = SERVICE_LIFE["long"]

# P27: flat annual-distance sensitivity cases, km/yr (base case uses P57 by age).
FLAT_ANNUAL_KM = (5_000, 10_000, 15_000, 20_000)


# ---------------------------------------------------------------------------
# Cars
# ---------------------------------------------------------------------------

# Dolphin consumption cases (register IDs). Cold case P05 is not used for Thailand.
DOLPHIN_CONSUMPTION = {"base": "P03", "low": "P04", "high": "P06"}

# Incumbents: register ID of fuel economy, and the basis of that figure, which decides
# whether the P58 gap applies:
#   eco_sticker  -> lab figure; apply P58 gap cases (main results)
#   unclear      -> basis unknown (P60 note); apply P58 gap only as a sensitivity
#   illustrative -> scenario value, no gap
# powertrain decides the like-for-like successor in the "keep" baseline: a NEW car of the
# same powertrain at new-car efficiency (gasoline -> P62 eco car, hybrid -> P25 Honda City).
INCUMBENTS = {
    "honda_city": {"id": "P25", "basis": "eco_sticker", "powertrain": "hybrid"},
    "fleet_average": {"id": "P60", "basis": "unclear", "powertrain": "gasoline"},
    "older_car": {"id": "P61", "basis": "illustrative", "powertrain": "gasoline"},
    "eco_car": {"id": "P62", "basis": "eco_sticker", "powertrain": "gasoline"},
}

# New-car production emissions for the aggregate model (register IDs).
NEW_CAR_PRODUCTION = {"gasoline": "P47", "hybrid": "P48"}


# ---------------------------------------------------------------------------
# Fleet model (aggregate): survival and calendar-year accounting (Luke, 2026-11-15)
# ---------------------------------------------------------------------------

# Logistic survival cases: register IDs of L and beta. P71/P72 are fitted by
# scripts/calibrate_survival.py (DLT age snapshots); P73 is the L = 20 short-life
# sensitivity, used with the fitted beta (P72).
SURVIVAL_CASES = {
    "fitted": {"L": "P71", "beta": "P72"},
    "short_life": {"L": "P73", "beta": "P72"},
}
FLEET_SIZE_ID = "P74"  # N, end-2025 รย.1 stock, fixed in every year
DEFAULT_SURVIVAL = "fitted"

# P81: "Decisions 2026-2037 reported; every later cohort chosen separately; accounting to
# 2080 (default); reporting total 2026-2050". The planner chooses each cohort's new-car
# type separately on the long accounting window (to 2080); 2026-2037 (= T0..T_END) are the
# headline decision years. From the same simulation the 2026-2050
# total is reported as the policy-relevant total. P81 note: 2050 and 2055 window ends are
# sensitivities that show the truncation effect.
DECISION_YEARS = range(T0, T_END + 1)


class AfterDecision(str, Enum):
    """New-car mix after the last decision year (2037)."""

    # Default (P81, Luke 11/16/2026): each later cohort is chosen separately by the same
    # separable rule as 2026-2037. (The earlier rule, repeating the 2037 mix, is removed.)
    OPTIMIZE = "optimize"
    FIXED = "fixed"  # a given mix (AggSetup.after_mix) every later year


DEFAULT_AFTER_DECISION = AfterDecision.OPTIMIZE

# Accounting window ends (calendar-year accounting from T0), P81. Grids frozen after 2037.
WINDOW_END = {"default": 2080, "2050": 2050, "2055": 2055}
REPORTING_END = 2050  # P81: policy-relevant total 2026-2050, from the same simulation

# Starting-fleet composition. Default None: by fuel and age from the DLT fuel files
# (fleet.starting_fleet_by_type), diesel excluded (small-car scope). Optional: uniform
# shares by type, e.g. {"existing_gasoline": 1.0} (all P60, the earlier default).
DEFAULT_START_SHARES = None
