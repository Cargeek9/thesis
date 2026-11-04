"""Tests for thesis.grids."""

import numpy as np
import pytest

from thesis import grids, params
from thesis.scenarios import CHINA_GRID, FLAT, THAI_GRID


def test_all_paths_load_and_validate():
    df = grids.load_paths()
    assert set(df["country"]) == {"China", "Thailand"}


def test_scenario_aliases_exist():
    for s in THAI_GRID.values():
        assert s in grids.scenarios("Thailand")
    for s in CHINA_GRID.values():
        assert s in grids.scenarios("China")


def test_anchor_times_ratio():
    # Thai main case (P54): ratio 0.463 in 2037
    assert grids.intensity("Thailand", THAI_GRID["main"], 2037) == pytest.approx(556.2 * 0.463)
    # China reference: base year 2024 equals the P16 anchor
    assert grids.intensity("China", CHINA_GRID["reference"], 2024) == pytest.approx(577.7)


def test_today_thai_grid_equals_anchor():
    for s in THAI_GRID.values():
        assert grids.intensity("Thailand", s, 2025) == pytest.approx(params.get("P19"))


def test_hold_flat_after_2037():
    s = THAI_GRID["main"]
    g37 = grids.intensity("Thailand", s, 2037)
    assert np.allclose(grids.intensity("Thailand", s, [2038, 2045, 2060]), g37)
    with pytest.raises(grids.GridError):
        grids.intensity("Thailand", s, 2038, beyond="error")


def test_china_frozen_at_2037_by_default():
    s = CHINA_GRID["reference"]
    g37 = grids.intensity("China", s, 2037)
    assert np.allclose(grids.intensity("China", s, [2040, 2050, 2056]), g37)
    full = grids.intensity("China", s, 2045, beyond="full_path")
    assert full < g37  # the path itself keeps falling
    assert grids.intensity("China", s, 2056, beyond="full_path") == grids.intensity("China", s, 2050, beyond="full_path")


def test_before_path_raises():
    with pytest.raises(grids.GridError):
        grids.intensity("Thailand", THAI_GRID["main"], 2020)


def test_vectorized_matches_scalar():
    years = np.arange(2026, 2038)
    vec = grids.intensity("Thailand", THAI_GRID["main"], years)
    assert vec.shape == years.shape
    assert vec == pytest.approx([grids.intensity("Thailand", THAI_GRID["main"], y) for y in years])


def test_flat_and_anchor_override():
    assert np.allclose(grids.intensity("Thailand", FLAT, np.arange(2026, 2050)), params.get("P19"))
    assert grids.intensity("Thailand", FLAT, 2030, anchor_id="P63") == pytest.approx(434.0)


def test_paths_decline():
    for s in THAI_GRID.values():
        r = grids.ratio("Thailand", s, np.arange(2025, 2038))
        assert np.all(np.diff(r) <= 1e-12)
