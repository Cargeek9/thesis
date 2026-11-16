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


# --- Fuel files ---------------------------------------------------------------------


def test_fuel_stock_2025_ry1():
    fs = D.fuel_stock()
    assert fs["รวม"] == 12_522_390
    assert fs["เบนซิน"] == 7_243_973
    assert fs["ดีเซล"] == 3_847_883
    assert fs["เบนซิน-ไฟฟ้า"] == 581_416
    assert fs["ไฟฟ้า"] == 272_779
    assert fs["เบนซิน-ไฟฟ้าแบบเสียบปลั๊ก"] == 80_846
    assert fs["ไม่ระบุ"] == 2_943


def test_fuel_newreg_2025_ry1():
    r = D.fuel_newreg(2025)
    assert r["รวม"] == 530_249
    assert r["เบนซิน-ไฟฟ้า"] == 136_323
    assert r["เบนซิน"] == 132_967
    assert r["ดีเซล"] == 122_804
    assert r["ไฟฟ้า"] == 118_722


def test_every_fuel_column_mapped():
    for counts in [D.fuel_stock()] + [D.fuel_newreg(y) for y in D.fuel_newreg_years()]:
        assert set(counts) - {"รวม"} <= set(D.FUEL_MAP)


def test_by_fuel_type_spreads_unspecified():
    fs = D.fuel_stock()
    t = D.by_fuel_type(fs, include_excluded=True)
    assert t.sum() == pytest.approx(fs["รวม"])
    known = {k: sum(v for c, v in fs.items() if D.FUEL_MAP.get(c) == k) for k in D.ALL_FUEL_TYPES}
    assert t["ev"] == pytest.approx(known["ev"] * fs["รวม"] / sum(known.values()))
    assert known["gasoline"] > fs["เบนซิน"]  # gas blends counted as gasoline


def test_small_car_scope_drops_every_diesel_column():
    fs = D.fuel_stock()
    diesel_cols = ["ดีเซล", "ดีเซล-ไฟฟ้า", "ดีเซล-ไฟฟ้าแบบเสียบปลั๊ก", "LPGและดีเซล", "CNG-ดีเซล"]
    assert all(D.FUEL_MAP[c] == "diesel" for c in diesel_cols)
    t = D.by_fuel_type(fs)
    assert list(t.index) == list(D.FUEL_TYPES) and "diesel" not in t.index
    # Full allocation minus diesel: P74 = 8,661,292 (spreading unspecified only over the
    # non-diesel types instead would give 8,662,199)
    assert t.sum() == pytest.approx(8_661_292, abs=0.5)
    assert D.fuel_mix(D.fuel_newreg(2025)).sum() == pytest.approx(1.0)
