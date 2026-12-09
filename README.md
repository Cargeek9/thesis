# Chinese EV carbon footprints and vehicle replacement in Thailand

Luke Yang, AM 99r senior thesis (Applied Math with Economics), Fall 2026.
Adviser: Professor James Stock.

This repository holds the emissions model behind the thesis. The case vehicle is the BYD
Dolphin, built in Thailand and in China. It is compared with the Honda City hybrid and a
small gasoline eco car. Scope: Dolphin-sized passenger cars (diesel excluded).

## Questions

1. **Aggregate (core).** A planner chooses which car type (gasoline, hybrid, EV) replaces
   each car that retires in Thailand's private-car fleet each year. Key result: the
   *crossover year*, the first year a new EV has lower expected lifetime emissions than a
   new hybrid as Thailand's grid decarbonizes.
2. **Individual.** An owner of a working car chooses when, if ever, to replace it, and
   with what. Gives the optimal replacement year and carbon payback.
3. **Localization.** How building the Dolphin in Thailand instead of China changes its
   production emissions.
4. **Link (next semester).** The carbon price that makes owners' cost-minimizing choices
   match the planner's emissions-minimizing choices (`src/thesis/costs.py` is a stub).

## Model in brief

- **Per car.** Production emissions plus use emissions: km driven by age × consumption ×
  carbon intensity (well-to-wheel fuel, or the grid for the EV). Dolphin production
  scales with the producing country's grid through an electricity share α.
- **Grids.** Thai and Chinese intensity anchors (lifecycle, kg CO2e/kWh) times scenario
  paths (IEA/EGAT for Thailand to 2037; IEA scenarios plus a 1.5°C bound and a policy floor for China), held flat after 2037.
- **Individual model.** A Kim et al. (2003)-style dynamic program over replacement years
  and car types. The incumbent's production is sunk.
- **Fleet model.** A fixed fleet of 8.66 M cars, aged with a logistic survival curve
  calibrated on Thai DLT registration data. New sales each year equal retirements. Emissions
  are counted by calendar year over 2026-2080, with 2026-2050 reported as the
  policy-relevant total.
- **Thresholds.** α (electricity share of production) and δ (other Thai-vs-China
  production differences) have no reliable point estimates. They are swept and reported
  as threshold maps.
- **Real-world fuel-economy gap.** Results that depend on hybrid or eco-car fuel economy
  are reported under three gap cases (face value, WLTP-era, NEDC-analogue).

The full specification, every modeling decision with its date, and the limitations are in
[CLAUDE.md](CLAUDE.md). That file is also the working instructions for the AI coding
assistant used on this project, so it reads as a design log.

## Repository layout

| Path | Contents |
|---|---|
| `data/register.csv` | Every model parameter by ID (P01, P02, ...), with source, vintage and boundary. Exported from the master Google Sheet. No numbers are hardcoded in the code. |
| `data/sources.csv` | Full citations for the register's source IDs (S01, ...). |
| `data/grid_paths.csv` | Grid scenario paths as ratios to the anchor year. |
| `data/raw/dlt/` | Thai Department of Land Transport registration files. See [data/README.md](data/README.md). |
| `src/thesis/` | Model code: `params` (register), `scenarios` (scenario cases and switches), `grids`, `vehicles`, `individual`, `dlt_data`, `fleet`, `aggregate`. |
| `tests/` | pytest suite: hand-checked values, calibration recovery and consistency checks. |
| `scripts/` | One script per figure or table. |
| `outputs/` | Figures (PNG) and tables (CSV) produced by the scripts. |

## Figures and tables

| Script | Outputs | Shows |
|---|---|---|
| `calibrate_survival.py` | `survival_fit.json`, `survival_curve.csv`, `survival_fit_table.csv`, `rebuilt_age_2025.csv`, `removals.csv` | Fit of the fleet survival curve to DLT age snapshots, 2020-2025 |
| `fleet_retirements.py` | `retirements.csv` | Retirements (= new sales) per year, fitted and 20-year survival |
| `crossover_by_grid.py` | `crossover_by_grid.png/.csv` | Per-car crossover year, EV vs hybrid and EV vs eco car, by Thai grid, gap case and α |
| `planner_mix.py` | `planner_mix.png/.csv`, `planner_totals.csv` | Planner's new-car mix by year and fleet emissions vs keeping the 2025 sales mix |
| `individual_by_age.py` | `individual_by_age.png/.csv` | Optimal replacement for an individual owner by incumbent car and age |
| `threshold_maps.py` | `threshold_maps.png/.csv` | Thai-built minus China-built Dolphin production emissions over α × δ |
| `sensitivities.py` | `sensitivities.png/.csv`, `sensitivities_per_car_life.csv` | Shorter survival, accounting-window end, survival-weighted vs fixed-life per-car totals |

Every script prints its key numbers to the terminal, and each output labels its scenario,
gap case and accounting window.

## Running it

Requires [uv](https://docs.astral.sh/uv/) (Python 3.13+, installed automatically).

```sh
uv run pytest                               # 202 tests, about 10 s
uv run python scripts/planner_mix.py        # any script; each takes under 10 s
```

One test is skipped on purpose: half of the Campbell and Geyer (2026) check needs inputs
from the paper's supplementary materials, which we do not have.

## Status and open decisions

Done: parameter register, grid paths, per-car emissions, the individual dynamic program,
fleet survival calibration, and the fleet planner with calendar-year accounting.

Open:
- End-of-horizon treatment in the individual model: option (a) truncation at 2037 or
  (b) an extended horizon. Both are built and (a) is the default; this is pending your
  input.
- Learning by doing in the fleet model, which needs parameters.
- The economics layer (carbon price), next semester.
