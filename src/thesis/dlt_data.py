"""Thai Department of Land Transport (DLT) registration data, private cars (รย.1).

Files in data/raw/dlt/ (years in the files are Buddhist Era; Gregorian = BE - 543):

- cumulative_number_registered_vehicles.csv: year-end registered stock by category,
  1989-2025. Columns: law type, vehicle type, year (BE), count, unit.
- agecar_31Dec<YYYY>.xls: year-end registered stock by age band, national sheet
  ("ทั่วประเทศ"). Bands: <1, 1, ..., 10 years, 11-15, 16-20, >20, unspecified.
- newcar_<YYYY> - w.xlsx: new registrations in the year, national ("Whole Kingdom")
  column of the "Total" sheet (2021-2023 workbooks have a single sheet named after the
  year instead). Consistency check only; the 2026 file covers part of the year.

Only private passenger cars of up to 7 seats are used: rows whose label starts "รย. 1"
followed by a non-digit (so "รย. 10" tour taxis and "รย. 11"-"รย. 18" are excluded).

Age convention: the snapshot at 31 December of year Y counts cars by completed years of
age. "<1" is age 0 (registered during Y); ">20" is ages 21 and up.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

from thesis.params import DATA_DIR

DLT_DIR = DATA_DIR / "raw" / "dlt"
BE_OFFSET = 543

# รย. 1 exactly (not รย. 10 ... รย. 18); spacing after the dot varies between files.
_RY1_RE = re.compile(r"^\s*รย\.\s*1(?!\d)")

# Age bands in snapshot order: (label, first age, last age). None = open-ended.
AGE_BANDS: tuple[tuple[str, int, int | None], ...] = (
    ("<1", 0, 0),
    *((str(a), a, a) for a in range(1, 11)),
    ("11-15", 11, 15),
    ("16-20", 16, 20),
    (">20", 21, None),
)
BAND_LABELS = tuple(b[0] for b in AGE_BANDS)  # the 14 bands used in calibration
UNSPECIFIED = "unspecified"
_HEADER_FIRST_BAND = "<1 ปี"


def is_ry1(label) -> bool:
    return isinstance(label, str) and bool(_RY1_RE.match(label))


def to_gregorian(be_year: int) -> int:
    return int(be_year) - BE_OFFSET


# ---------------------------------------------------------------------------
# Year-end stock, 1989-2025
# ---------------------------------------------------------------------------


@lru_cache(maxsize=None)
def stock_by_year(path: str | Path = DLT_DIR / "cumulative_number_registered_vehicles.csv") -> pd.Series:
    """Year-end registered รย.1 stock, indexed by Gregorian year."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    law, vtype, year, count = df.columns[:4]
    ry1 = df[df[vtype].map(is_ry1)]
    if ry1[year].duplicated().any():
        raise ValueError("More than one รย.1 row for some year in the cumulative file")
    s = pd.Series(
        ry1[count].astype(int).to_numpy(),
        index=pd.Index(ry1[year].astype(int).map(to_gregorian), name="year"),
        name="stock",
    ).sort_index()
    if not (s.index.to_series().diff().dropna() == 1).all():
        raise ValueError("Cumulative stock years are not contiguous")
    return s


# ---------------------------------------------------------------------------
# Age snapshots, 2020-2025
# ---------------------------------------------------------------------------


def _snapshot_files() -> dict[int, Path]:
    out = {}
    for p in sorted(DLT_DIR.glob("agecar_31Dec*.xls")):
        m = re.search(r"(\d{4})\.xls$", p.name)
        if m:
            out[int(m.group(1))] = p
    return out


def _read_snapshot(path: Path) -> dict[str, int]:
    import xlrd  # optional dependency for .xls

    book = xlrd.open_workbook(str(path))
    sheet = book.sheet_by_name("ทั่วประเทศ")
    header_row = header_col = None
    for r in range(sheet.nrows):
        for c in range(sheet.ncols):
            if str(sheet.cell_value(r, c)).strip() == _HEADER_FIRST_BAND:
                header_row, header_col = r, c
                break
        if header_row is not None:
            break
    if header_row is None:
        raise ValueError(f"{path.name}: no header cell {_HEADER_FIRST_BAND!r}")

    # Bands: 14 age bands, then "ไม่ระบุ" (unspecified); "รวม" (total) is just left of "<1 ปี".
    labels = [*BAND_LABELS, UNSPECIFIED]
    rows = [r for r in range(header_row + 1, sheet.nrows) if is_ry1(str(sheet.cell_value(r, 0)))]
    if len(rows) != 1:
        raise ValueError(f"{path.name}: expected one รย.1 row, found {len(rows)}")
    r = rows[0]
    out = {lab: int(round(float(sheet.cell_value(r, header_col + i) or 0))) for i, lab in enumerate(labels)}
    out["total"] = int(round(float(sheet.cell_value(r, header_col - 1))))
    if sum(out[lab] for lab in labels) != out["total"]:
        raise ValueError(f"{path.name}: age bands do not sum to the total")
    return out


@lru_cache(maxsize=None)
def age_bands() -> pd.DataFrame:
    """Year-end รย.1 counts by age band: tidy table with columns year, band, count.

    Bands are BAND_LABELS plus "unspecified"; the snapshot total is in total_by_snapshot().
    """
    recs = []
    for year, path in _snapshot_files().items():
        snap = _read_snapshot(path)
        recs += [{"year": year, "band": b, "count": snap[b]} for b in (*BAND_LABELS, UNSPECIFIED)]
    if not recs:
        raise FileNotFoundError(f"No agecar_31Dec*.xls files in {DLT_DIR}")
    df = pd.DataFrame(recs)
    df["band"] = pd.Categorical(df["band"], categories=[*BAND_LABELS, UNSPECIFIED], ordered=True)
    return df.sort_values(["year", "band"]).reset_index(drop=True)


def age_bands_wide() -> pd.DataFrame:
    """age_bands() as a year x band table."""
    return age_bands().pivot(index="year", columns="band", values="count")


def total_by_snapshot() -> pd.Series:
    """Snapshot totals (including unspecified), indexed by year."""
    return age_bands().groupby("year")["count"].sum().rename("stock")


def stock_for_rebuild() -> pd.Series:
    """Year-end stock for the age-structure rebuild: the cumulative file, with the
    age-snapshot totals substituted for 2020-2025 where they differ."""
    s = stock_by_year().copy()
    snap = total_by_snapshot()
    s.loc[snap.index] = snap.to_numpy()
    return s


# ---------------------------------------------------------------------------
# New registrations (consistency check)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=None)
def new_registrations(year: int) -> int:
    """New รย.1 registrations in `year`, whole kingdom (newcar_<year> - w.xlsx)."""
    import openpyxl

    path = DLT_DIR / f"newcar_{year} - w.xlsx"
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        ws = wb["Total"] if "Total" in wb.sheetnames else wb[wb.sheetnames[0]]
        rows = list(ws.iter_rows(values_only=True))
    finally:
        wb.close()
    col = None
    for row in rows:
        for j, v in enumerate(row):
            if isinstance(v, str) and v.strip() in ("Whole Kingdom", "ทั่วประเทศ"):
                col = j
                break
        if col is not None:
            break
    if col is None:
        raise ValueError(f"{path.name}: no 'Whole Kingdom' column")
    hits = [row[col] for row in rows if is_ry1(str(row[0]).strip() if row[0] else "")]
    if len(hits) != 1:
        raise ValueError(f"{path.name}: expected one รย.1 row, found {len(hits)}")
    return int(hits[0])


def new_registration_years() -> list[int]:
    return sorted(
        int(m.group(1))
        for p in DLT_DIR.glob("newcar_*.xlsx")
        if (m := re.match(r"newcar_(\d{4})", p.name))
    )
