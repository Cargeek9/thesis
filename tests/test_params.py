"""Tests for thesis.params (see 'Tests the code must pass' in CLAUDE.md)."""

import numpy as np
import pytest

from thesis import params as P


def test_unit_conversion_to_grams_and_per_km():
    assert P.get("P08") == pytest.approx(6.5e6)  # t -> g
    assert P.unit("P08") == "g CO2e"
    assert P.get("P09") == pytest.approx(69_000)  # kg/kWh -> g/kWh (battery)
    assert P.get("P16") == pytest.approx(577.7)  # kg/kWh -> g/kWh
    assert P.get("P19") == pytest.approx(556.2)
    assert P.get("P20") == pytest.approx(468.2)  # t/MWh -> g/kWh
    assert P.get("P23") == pytest.approx(1752.4)  # kg/L -> g/L
    assert P.get("P03") == pytest.approx(0.193)  # kWh/100 km -> kWh/km
    assert P.get("P60") == pytest.approx(0.0786)  # L/100 km -> L/km
    assert P.get("P25") == 27.8  # km/L unchanged


def test_number_formats():
    assert P.get("P14") == 240_000  # thousands separator
    assert P.get("P17") == pytest.approx(0.10)  # percent -> fraction
    assert P.get("P13") == pytest.approx(-7.8)


def test_text_cells_raise():
    for pid in ("P58", "P27", "P34"):  # multi-case text, blank
        with pytest.raises(P.ParameterError):
            P.get(pid)
    with pytest.raises(P.ParameterError):
        P.get("P999")


def test_P10_from_components():
    m0 = P.get("P08") + P.get("P01") * P.get("P09")
    assert m0 == pytest.approx(10_673_120)  # 10.673 t
    assert m0 == pytest.approx(P.get("P10"), abs=0.005e6)  # register rounds to 10.67


def test_P15_from_components():
    m0 = (P.get("P11") + P.get("P12") + P.get("P13")) * P.get("P14")
    assert m0 == pytest.approx(11.88e6)
    assert P.get("P15") == pytest.approx(11.88e6)


def test_dolphin_on_todays_thai_grid():
    assert P.get("P03") * P.get("P19") == pytest.approx(107.35, abs=0.005)


def test_E20_well_to_wheel():
    assert P.get("P23") + P.get("P24") == pytest.approx(2126.6)


def test_P57_mileage_formula():
    b0, b1 = P.linear_in_age("P57")
    assert (b0, b1) == pytest.approx((20_991.61, -685.22))
    assert b0 + 10 * b1 == pytest.approx(14_139.41)  # register note: ~14,139 at age 10


def test_sweeps_P69_P70():
    alpha = P.sweep("P69")
    assert len(alpha) == 21 and alpha[0] == 0 and alpha[-1] == 1
    assert np.allclose(np.diff(alpha), 0.05)
    delta = P.sweep("P70")
    assert len(delta) == 41
    assert delta[0] == pytest.approx(-2e6) and delta[-1] == pytest.approx(2e6)  # t -> g
    assert 0 in delta
