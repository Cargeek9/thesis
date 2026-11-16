"""Tests for thesis.dlt_data (DLT รย.1 registration data)."""

import pytest

from thesis import dlt_data as D


def test_ry1_label_match_excludes_ry10_and_up():
    assert D.is_ry1("รย. 1 รถยนต์นั่งส่วนบุคคลไม่เกิน 7 คน")
    assert D.is_ry1("    รย. 1 รถยนต์นั่งส่วนบุคคลไม่เกิน 7 คน Sedan")
    assert D.is_ry1("รย.1 x")
    assert not D.is_ry1("รย. 10 รถยนต์บริการทัศนาจร")
    assert not D.is_ry1("รย.12 รถจักรยานยนต์")
    assert not D.is_ry1("รย. 18 รถยนต์รับจ้าง")


def test_stock_by_year():
    s = D.stock_by_year()
    assert s.index.min() == 1989 and s.index.max() == 2025
    assert len(s) == 2025 - 1989 + 1
    assert s.loc[2025] == 12_522_390
    assert s.loc[1989] == 637_243  # BE 2532


def test_age_bands_2025():
    w = D.age_bands_wide()
    assert list(w.index) == list(range(2020, 2026))
    assert list(w.columns) == [*D.BAND_LABELS, D.UNSPECIFIED]
    assert len(D.BAND_LABELS) == 14
    assert w.loc[2025].sum() == 12_522_390
    assert w.loc[2025, "<1"] == 500_764


def test_snapshot_totals_used_for_rebuild():
    s = D.stock_for_rebuild()
    snap = D.total_by_snapshot()
    assert (s.loc[snap.index] == snap).all()
    assert s.loc[2019] == D.stock_by_year().loc[2019]


def test_new_registrations_2025_close_to_under_one_year():
    n = D.new_registrations(2025)
    assert n == 506_439
    lt1 = D.age_bands_wide().loc[2025, "<1"]
    assert n / lt1 - 1 == pytest.approx(0.0113, abs=0.001)
    assert abs(n / lt1 - 1) < 0.012


def test_new_registrations_older_layout():
    # 2021-2023 workbooks have one sheet named after the year instead of "Total"
    assert D.new_registrations(2021) == 515_957
