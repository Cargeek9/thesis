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
    """What to do for years past the last year in a grid path (Thai paths stop at 2037)."""

    HOLD_FLAT = "hold_flat"  # default: hold the last year's intensity
    ERROR = "error"  # raise, to catch unintended extrapolation


DEFAULT_END_OF_HORIZON = EndOfHorizon.SPREAD
DEFAULT_BEYOND_PATH = BeyondPath.HOLD_FLAT


# ---------------------------------------------------------------------------
# Individual-model driving and incumbent settings (Luke, 2026-11-04)
# ---------------------------------------------------------------------------

# Incumbent age in t0 is an input. Headline examples use 10 years (the average Thai
# passenger car is over 10 years old); sweeps cover 0..20.
DEFAULT_INCUMBENT_AGE = 10
INCUMBENT_AGE_SWEEP = range(0, 21)


class MileageRule(str, Enum):
    """Annual km after replacement (P57 mileage by age)."""

    # Base: km follow the incumbent's age path in every pathway, so household driving is
    # the same whether or not it replaces the car.
    HOUSEHOLD = "household"
    # Rebound sensitivity: after replacement, mileage resets to the new car's age.
    REBOUND = "rebound"


DEFAULT_MILEAGE_RULE = MileageRule.HOUSEHOLD
