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
import warnings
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


# ---------------------------------------------------------------------------
# Fleet and new registrations by fuel (รย.1)
# ---------------------------------------------------------------------------

# Fuel column -> model fuel type. Every column header in the DLT fuel files must appear
# here (unknown headers raise), so a new column cannot be dropped silently.
#   gasoline: เบนซิน plus every gas/blend column that runs on gasoline or gas (LPG, CNG,
#             LNG, gasoline-ethanol, and the LPG-gasoline mild hybrid). Gas-converted cars
#             are counted as gasoline cars: they are gasoline engines, and their gas use
#             is not modeled separately.
#   diesel:   ดีเซล and the diesel blends, diesel hybrids and diesel plug-ins. OUT OF SCOPE
#             (Dolphin-sized cars only; hardly any small diesels are sold): labeled
#             only so they can be dropped from the fleet.
#   hybrid:   เบนซิน-ไฟฟ้า (gasoline hybrids, HEV).
#   ev:       ไฟฟ้า (battery EVs).
#   phev:     gasoline plug-in hybrids (incumbent only).
#   None:     unspecified, hydrogen, and no fuel: spread across the types in proportion.
FUEL_MAP: dict[str, str | None] = {
    "เบนซิน": "gasoline",
    "ก๊าซ LPG": "gasoline",
    "LPGและเบนซิน": "gasoline",
    "CNG": "gasoline",
    "CNG-เบนซิน": "gasoline",
    "CNG-LPG": "gasoline",
    "CNG-LPG-เบนซิน": "gasoline",
    "LPG-เบนซิน-ไฟฟ้า": "gasoline",
    "LNG": "gasoline",
    "เบนซิน-เอทานอล": "gasoline",
    "ดีเซล": "diesel",
    "LPGและดีเซล": "diesel",
    "CNG-ดีเซล": "diesel",
    "ดีเซล-ไฟฟ้า": "diesel",
    "LPG-ดีเซล-ไฟฟ้า": "diesel",
    "LNG - ดีเซล": "diesel",
    "เบนซิน-ไฟฟ้า": "hybrid",
    "ไฟฟ้า": "ev",
    "เบนซิน-ไฟฟ้าแบบเสียบปลั๊ก": "phev",
    "ดีเซล-ไฟฟ้าแบบเสียบปลั๊ก": "diesel",
    "LPG-เบนซิน-ไฟฟ้าแบบเสียบปลั๊ก": "phev",
    "LPG-ดีเซล-ไฟฟ้าแบบเสียบปลั๊ก": "diesel",
    "ไม่ระบุ": None,
    "ไฮโดรเจน": None,
    "ไม่ใช้เชื้อเพลิง": None,
}
ALL_FUEL_TYPES = ("gasoline", "diesel", "hybrid", "ev", "phev")
EXCLUDED_FUEL_TYPES = ("diesel",)  # outside the small-car scope
FUEL_TYPES = tuple(k for k in ALL_FUEL_TYPES if k not in EXCLUDED_FUEL_TYPES)  # in scope
_TOTAL_CELL = "รวม"


def _norm(x) -> str:
    return " ".join(str(x).split()) if x is not None else ""


def _fuel_row(rows: list[list], name: str) -> dict[str, int]:
    """Find the fuel header row (the one containing the cell "รวม") and the รย.1 row."""
    hdr_i = hdr_j = None
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            if _norm(v) == _TOTAL_CELL:
                hdr_i, hdr_j = i, j
                break
        if hdr_i is not None:
            break
    if hdr_i is None:
        raise ValueError(f"{name}: no fuel header row with cell {_TOTAL_CELL!r}")
    header = [_norm(v) for v in rows[hdr_i]]
    hits = [r for r in rows[hdr_i + 1 :] if is_ry1(_norm(r[0]))]
    if len(hits) != 1:
        raise ValueError(f"{name}: expected one รย.1 row, found {len(hits)}")
    row = hits[0]
    out = {}
    for j in range(hdr_j, len(header)):
        h = header[j]
        if not h:
            continue
        v = row[j] if j < len(row) else 0
        out[h] = int(round(float(v))) if v not in (None, "") else 0
    unknown = set(out) - set(FUEL_MAP) - {_TOTAL_CELL}
    if unknown:
        raise ValueError(f"{name}: unmapped fuel columns {sorted(unknown)}; add them to FUEL_MAP")
    diff = sum(v for k, v in out.items() if k != _TOTAL_CELL) - out[_TOTAL_CELL]
    if abs(diff) > 1e-4 * out[_TOTAL_CELL]:
        raise ValueError(f"{name}: fuel columns differ from the total by {diff:+,}")
    if diff:  # source rounding, e.g. 2022 รย.1 columns sum to 610,129 vs total 610,130
        warnings.warn(f"{name}: รย.1 fuel columns differ from the stated total by {diff:+,}", stacklevel=2)
    return out


@lru_cache(maxsize=None)
def fuel_stock(path: str | Path = DLT_DIR / "fuel_stock_2025.xlsx") -> dict[str, int]:
    """รย.1 stock by DLT fuel column at the end of 2025 (first, national, sheet); key "รวม" = total."""
    import openpyxl

    path = Path(path)
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        rows = [list(r) for r in wb[wb.sheetnames[0]].iter_rows(values_only=True)]
    finally:
        wb.close()
    return _fuel_row(rows, path.name)


def fuel_newreg_years() -> list[int]:
    return sorted(int(m.group(1)) for p in DLT_DIR.glob("fuel_newreg_*.xls")
                  if (m := re.match(r"fuel_newreg_(\d{4})\.xls$", p.name)))


@lru_cache(maxsize=None)
def fuel_newreg(year: int) -> dict[str, int]:
    """รย.1 registrations by DLT fuel column during `year` (first, national, sheet)."""
    import xlrd

    path = DLT_DIR / f"fuel_newreg_{year}.xls"
    sh = xlrd.open_workbook(str(path)).sheet_by_index(0)
    rows = [[c.value for c in sh.row(r)] for r in range(sh.nrows)]
    return _fuel_row(rows, path.name)


def by_fuel_type(counts: dict[str, int], include_excluded: bool = False) -> pd.Series:
    """Map DLT fuel columns to fuel types; spread unspecified cars in proportion.

    Unspecified cars are spread over ALL types (diesel included), and diesel is then
    dropped unless include_excluded: the in-scope fleet is the full allocation minus the
    diesel cars. For the 2025 stock this gives P74 (8,661,292).
    """
    s = pd.Series(0.0, index=list(ALL_FUEL_TYPES))
    unspec = 0.0
    for col, n in counts.items():
        if col == _TOTAL_CELL:
            continue
        t = FUEL_MAP[col]
        if t is None:
            unspec += n
        else:
            s[t] += n
    s = s + unspec * s / s.sum()
    return s if include_excluded else s[list(FUEL_TYPES)]


def fuel_mix(counts: dict[str, int], include_excluded: bool = False) -> pd.Series:
    """Fuel-type shares; without excluded types the in-scope shares are rescaled to 1."""
    s = by_fuel_type(counts, include_excluded)
    return s / s.sum()
