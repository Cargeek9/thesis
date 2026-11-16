"""Cases transcribed into thesis.scenarios must still match their register cells."""

import pytest

from thesis import params as P
from thesis import scenarios as S


def _cell(pid):
    return P.raw(pid).replace(",", "").replace("–", "-")


def _pct(x):
    return f"{x * 100:g}%"


@pytest.mark.parametrize(
    "pid, tokens",
    [
        ("P28", [str(S.T0), f"{S.CANDIDATE_YEARS[0]}-{S.CANDIDATE_YEARS[-1]}", str(S.T_END)]),
        ("P58", [_pct(v) for v in S.REAL_WORLD_GAP.values()]),
        ("P64", [f"{v:g}" for v in S.BATTERY_FACTOR_KG_PER_KWH.values() if not isinstance(v, str)] + ["P09"]),
        ("P67", [_pct(v) for v in S.EFFICIENCY_GAIN.values()]),
        ("P66", [str(v) for v in S.SERVICE_LIFE.values()]),
        ("P27", [str(v) for v in S.FLAT_ANNUAL_KM]),
    ],
)
def test_transcribed_cases_match_register(pid, tokens):
    cell = _cell(pid)
    for t in tokens:
        assert t in cell, f"{t!r} not found in {pid}: {P.raw(pid)!r}"


def test_near_term_window_in_P28_note():
    note = P.param("P28").row["Claude note"].replace("\u2013", "-")
    w = S.NEAR_TERM_WINDOW
    assert f"{w[0]}-{w[-1]}" in note


def test_incumbent_and_dolphin_ids_exist():
    for car in S.INCUMBENTS.values():
        P.get(car["id"])
    for pid in S.DOLPHIN_CONSUMPTION.values():
        P.get(pid)
    assert "P05" not in S.DOLPHIN_CONSUMPTION.values()  # cold case not used


def test_P81_windows_match_register():
    cell = _cell("P81")
    d = S.DECISION_YEARS
    assert f"{d[0]}-{d[-1]}" in cell
    assert str(S.WINDOW_END["default"]) in cell
    assert f"{S.T0}-{S.REPORTING_END}" in cell
    note = P.param("P81").row["Notes"]
    assert all(str(S.WINDOW_END[k]) in note for k in ("2050", "2055"))


def test_max_age_from_P80():
    from thesis import fleet as F

    assert F.MAX_AGE == P.get("P80") == 60
