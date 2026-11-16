# Data

All model inputs are read from the files below. Nothing is hardcoded in `src/`. The
Google Sheet is the master copy of `register.csv` and `sources.csv`: Claude Code never
edits them; it proposes rows, and Luke adds them to the Sheet and re-exports.

## Register and sources

- `register.csv`: exported Parameters tab, one row per parameter ID (P01, P02, ...).
  Columns: ID, Parameter, Symbol, Value, Unit, Evidence class, Model role, Source ID,
  Location in source, Geography, Vintage, Boundary, Transformation, Status, Claude note,
  Access date, Notes. Read by `thesis.params` (`get`, `linear_in_age`, `sweep`, `raw`),
  which converts to grams and per-km units on load. Multi-case text cells are transcribed
  in `thesis.scenarios`, and `tests/test_scenarios.py` checks them against the cells.
- `sources.csv`: full citations behind the register's Source IDs (S01, S02, ...).
  Columns: Source ID, Short name, Full citation, URL, Role, Claude check.

## Grid paths

- `grid_paths.csv`: one row per country, scenario and year. `ratio` is relative to
  `base_year`; multiply the anchor (`anchor_id`: P16 China, P19 Thailand) by the ratio.
  Paths are used only as ratios, never as absolute levels. Columns: country, scenario,
  register_id, year, ratio, base_year, anchor_id, interpolated, source_id, note.
  Thailand: `iea_egat_vre_plus_co2` (main, P54), `iea_egat_base` (P21),
  `iea_egat_vre_plus` (P22), `iea_egat_vre_plus_bess` (P55), to 2037.
  China: `iea_stated_policies` (reference), `iea_current_policies` (slow),
  `pathway_1p5C` (fast bound), `policy_floor` (P17), to 2050. Read by `thesis.grids`.

## raw/dlt/: Thai Department of Land Transport registration data

Years in these files are Buddhist Era (Gregorian = BE - 543). The model uses only
private passenger cars of up to 7 seats: rows "รย.1" / "รย. 1" (not "รย. 10" and up).
National sheet (ทั่วประเทศ) in every workbook. Read by `thesis.dlt_data`, which finds
header rows by searching for header cells, not by fixed positions.

| File | Content | Used for |
|---|---|---|
| `cumulative_number_registered_vehicles.csv` | Year-end registered stock by law type and vehicle type, 1989-2025 (BE 2532-2568). Columns: law type, vehicle type, year (BE), count, unit. Source S26. | Age-structure rebuild for the survival calibration. |
| `agecar_31Dec2020.xls` ... `agecar_31Dec2025.xls` | Year-end stock by age band: <1, 1, ..., 10 years, 11-15, 16-20, >20, unspecified. Header row found by the cell "<1 ปี". Source S27. | Survival calibration (P71, P72); 2025 starting fleet by age. The 2024 snapshot total is 120,591 below the cumulative file; the snapshot totals are used for 2020-2025. |
| `newcar_2021 - w.xlsx` ... `newcar_2026 - w.xlsx` | New registrations by month and province; "Total" sheet (2021-2023: a single sheet named after the year), "Whole Kingdom" column. 2026 is a partial year. Source S28. | Consistency check only (2025: 506,439 vs 500,764 cars aged <1). |
| `fuel_stock_2025.xlsx` | Stock by fuel type at 31 Dec 2025 (25 fuel columns plus unspecified). Header row found by the cell "รวม". | Starting fleet totals by fuel type; fleet size N (P74, diesel excluded). Source S29. |
| `fuel_newreg_2021.xls` ... `fuel_newreg_2025.xls` | Registrations by fuel type during each year. Header row found by the cell "รวม". The 2022 รย.1 columns sum to one car fewer than the stated total (source rounding; warned). The 2025 total (530,249) is about 5% above newcar_2025; only the fuel shares are used. | Fuel split of the recent ages (0-4) in the starting fleet; the 2025 registration-mix baseline (diesel removed) in `scripts/planner_mix.py`. Source S29. |

Fuel columns map to model types in `thesis.dlt_data.FUEL_MAP`: gasoline (เบนซิน plus
gas/blend columns), hybrid (เบนซิน-ไฟฟ้า), ev (ไฟฟ้า), phev (gasoline plug-ins). Every
diesel column is labeled "diesel" and dropped: the model covers Dolphin-sized cars only.
Unspecified cars are spread in proportion over all types before diesel is dropped, so the
in-scope 2025 fleet is P74 = 8,661,292. A new fuel column raises an error until it is
added to the map.

Sources: S26 (cumulative stock), S27 (age snapshots), S28 (new registrations), S29 (fuel
files), all from the DLT statistics portal.
