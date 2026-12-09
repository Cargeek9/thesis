# Thesis model: Chinese EV carbon footprints and vehicle replacement in Thailand

Luke Yang, Harvard College '27, AM 99r (Fall 2026) senior thesis, Applied Math with Economics.
Adviser: Professor James Stock. Case vehicle: BYD Dolphin, built in Thailand (and in China).


## Research questions

1. Aggregate (core): a planner chooses which car type (gasoline, hybrid, EV) replaces each car
   that retires each year. Key result: the crossover year when a new EV first has lower
   lifetime emissions than a new hybrid, as Thailand's grid decarbonizes.
2. Individual (decentralized counterpart): an owner of a working car chooses when, if ever,
   to replace it with a Dolphin. Optimal replacement year and payback.
3. Link (later, economics layer): the carbon price that makes owners' cost-minimizing choices
   match the planner's emissions-minimizing choices.
4. Localization: building the Dolphin in Thailand instead of China changes production emissions.

Scope: Dolphin-sized passenger cars only. New-car options are a Dolphin-class EV, the Honda City hybrid, and a small gasoline eco car. Diesel is excluded because hardly any small diesel cars are sold in Thailand.

## Model equations

Individual emissions of pathway p with replacement in year s (t0 = 2026, horizon T = 2037):

    E_p(s) = sum_{t<s} d_t * e_I,t  +  M_p(s)  +  sum_{t>=s} d_t * eta_t * g_TH(t)

- d_t: km driven in year t (age-dependent, P57); e_I,t: incumbent g/km (well-to-wheel);
  eta_t: Dolphin kWh/km (P03); g_TH(t): Thai grid intensity (P19 x grid path ratio).
- Production, China-built:  M_CN(s) = M0 * [(1 - alpha) + alpha * g_CN(s) / P16]
- Production, Thai-built:   M_TH(s) = M0 * [(1 - alpha) + alpha * g_TH(s) / P16] + delta_other
- The denominator is P16 (China 2024, 0.5777 kg/kWh), the grid vintage M0 represents. It is
  the same in every China scenario, so M_TH does not depend on the China case, and
  M_CN(2026) comes out slightly below M0.
- alpha (electricity share of production emissions) and delta_other are threshold
  parameters swept over ranges, not point estimates.
- Individual model formal structure: Kim et al. (2003) dynamic program, adapted so the first
  car's production emissions are sunk and replacements can be EVs or hybrids:
      f(i) = min_x [ u(i, x) + f(i + x) ],  f(i) = 0 for i > N
- Aggregate: expected lifetime emissions of a new car of type k bought in year t, under the
  survival curve (Luke, 2026-11-15):
      Lambda_k(t) = M_k(t) + sum_{a=0}^{A_max} S(a) m(a + 1) e_k(t, t + a)
  S from P71/P72, A_max = P80, m the P57 convention, e_k of model year t on the grid of
  year t + a, with model-year efficiency changes (P67). Fixed 16- and 20-year lives (P66)
  are sensitivities. Crossover = first t with Lambda_EV(t) < Lambda_HEV(t).
  Fleet version (calendar-year accounting, as in Milovanoff et al.'s fleet_lca_f.R): a fixed
  fleet of N cars ages by a survival curve; new sales = retirements, split by the planner:
      stock(y, a, k) = stock(y-1, a-1, k) * s(a)
      Total = sum_{y=2026}^{W} [ sum_k sales(y, k) M_k(y)
                                + sum_{a,k} stock(y, a, k) m(a + 1) e_k(y; model year y - a) ]
  Survival: S(a) = 1 - 1 / (1 + exp(-beta (a - L))), rescaled so S(0) = 1, max age
  A_max = P80 (60); s(a) = S(a) / S(a-1). With nothing linking years and the long window,
  the planner's switch to EVs equals the survival-weighted per-car crossover; learning by
  doing links years.

## Data: never hardcode numbers

- Every input comes from `data/register.csv` (exported Parameters tab), looked up by ID.
- Claude Code never edits data/register.csv; it proposes rows and Luke adds them to the
  Google Sheet and re-exports.
- Fleet data: Thai DLT registration files in `data/raw/dlt/`, read by `thesis.dlt_data`
  (years in the files are Buddhist Era; subtract 543). Private cars of up to 7 seats only:
  rows "รย. 1" (match exactly; "รย. 10" etc. are other categories). Cumulative year-end
  stock 1989-2025; age snapshots (31 Dec) 2020-2025, national sheet; new registrations
  2021-2026 (consistency check only; 2026 is a partial year).
- Grid paths come from `data/grid_paths.csv`: one row per country, scenario, and year, giving
  `ratio` relative to `base_year`. Multiply the anchor (`anchor_id`: P16 China, P19 Thailand)
  by the ratio. Do not parse the multi-value text cells in the register for grid paths.
- Some register cells hold text cases (e.g. P58 "0% (face value); 20%; 39%"). Put such cases
  in a small, clearly commented scenarios config that cites the register ID.
- Key IDs:
  - Dolphin: P01 battery 60.48 kWh; P03 19.3 kWh/100 km base; P04 16.7 low; P05 25.6 cold
    (-7C; not suitable for Thailand, not used); P06 24.1 highway high; P07 WLTP 15.9
    (comparison only).
  - Production M0: ICCT = P08 6.5 t + P01 x P09 69 kg/kWh = 10.673 t (China-scalable).
    Always compute M0 from P08, P01, P09. P10 (10.67, rounded) is a cross-check only.
    P15 Green NCAP = 11.88 t (generic global supply chain; fixed benchmark only).
  - Grids: P16 China 0.5777 kg/kWh (2024); P19 Thailand 0.5562 kg/kWh lifecycle; P20 Thai
    project factor 0.4682 (sensitivity); P63 marginal gas 0.434 (sensitivity).
  - Fuel: P23 E20 combustion, fossil only, 1.7881 kg/L (TGO on-road entry); P24 E20
    upstream 0.3742 kg/L. (Diesel rows P75-P79 were deleted: diesel is out of scope.)
  - Incumbents: P25 Honda City e:HEV 27.8 km/L; P60 fleet average 7.86 L/100 km;
    P61 older car 10 km/L; P62 new eco car 23.3 km/L. P58 real-world gap cases.
  - Driving: P57 mileage by age m(a) = 20,991.61 - 685.22a km/yr; P27 flat cases (sensitivity).
  - New-car production (aggregate): P47 gasoline 7.2 t; P48 hybrid 7.2 t (ICCT assumption).
  - Scenario rows: P64 battery range; P66 service life 16 or 20 yr; P67 efficiency gain;
    P68 resale displacement factor D; P65 China path cases.
  - Fleet: P71 survival L_s 29.09 yr and P72 beta 0.3433/yr (fitted; tests/test_fleet.py
    reruns the calibration and checks them to 0.5 yr and 0.01); P73 short-life L_s = 20
    (sensitivity, with P72 beta); P74 fleet size N = 8,661,292 (small-car scope: รย.1 excluding diesel;
    tests recompute it from the DLT files).
  - P80 maximum vehicle age A_max = 60. P81 windows: decisions 2026-2037; accounting to
    2080 (default); reporting total 2026-2050 (2050 and 2055 window ends as sensitivities).
  - Threshold parameters: P69 alpha, 0 to 1 step 0.05; P70 delta_other, -2 to +2 t CO2e
    step 0.1. Swept and reported as threshold maps, not point results. (P29 and P30,
    the older alpha and delta_other rows, were deleted from the register.)

## Modeling decisions (Luke, 2026-11-04)

- Units: code works in grams of CO2e and per-km consumption; params.py converts on load.
- Service life L (P66): default 20 (ICCT; consistent with Thailand's old fleet), 16 as a
  sensitivity. Report both.
- Incumbent age in t0 is an input: sweep 0 to L - 1, default 10 for headline examples
  (average Thai passenger car is over 10 years old). Maximum car age is L: the incumbent
  must retire at age L, and every new car is held at most L years.
- P57 mileage is floored at 0 km, with a warning whenever the floor is hit (linear curve
  extrapolated there).
- Base case ("household" mileage): annual km in every pathway equal the km of a reference
  pathway that keeps the incumbent to age L, then replaces it with a new car and follows
  that car's ages (resetting every L years). Driving is the same across pathways and never
  falls to zero. Switch: "rebound" sensitivity, where mileage resets to the new car's age
  after each replacement.
- End-of-horizon: build both; (a) is the default for now.
  (a) Horizon T = 2037. A car in service at T is charged M x (years held in horizon) / L;
      a car scrapped before T is charged its full M.
  (b) Common extended horizon to T + L - 1 for every pathway (2056 at L = 20). Every car
      bought by T is counted over its full life. Cars bought after T (still in service at
      T + L - 1) use option (a)'s proportional rule M x years held / L. The dynamic
      program chooses re-replacements, as in Kim et al. (2003).
- Grids after 2037: BOTH the Thai and Chinese grids are frozen at their 2037 values, for use
  and production, so Thai-built vs China-built comparisons are symmetric (BeyondPath
  HOLD_FLAT; FULL_PATH, which runs China to 2050, is a visible option).
- Dynamic program: every purchase, including the one forced by retirement at age L, is a
  free choice among the options (EVs, hybrid).
- "Keep" baseline for E_p(s) comparisons: keep the incumbent to age L, then a NEW car of the
  same powertrain at new-car efficiency (gasoline incumbents -> P62 eco car + P47; hybrid
  -> P25 Honda City + P48), like-for-like every L years. Not a copy of the old car.
- Payback is counted only within the incumbent's remaining life; otherwise report "no
  payback within remaining life", keeping the raw figure as a secondary output, e.g.
  "no payback (needs 16.7 years; car retires in 10)".
- Aggregate model: new cars are gasoline = P62 eco car + P47, hybrid = P25 Honda City + P48,
  EV = Dolphin (China- or Thai-built). No diesel (out of scope). Lambda_k(t) is the
  survival-weighted expected lifetime (per_car_basis "survival", default); fixed L-year
  lives (P66: 20, 16) are the "fixed" sensitivity, with the old option (a) truncation as a
  switch there only. Lambda and the crossover are per-car diagnostics; the fleet model
  uses calendar-year accounting (below).
  Learning by doing is pending its parameters.
- Report results under all three P58 gap cases whenever they depend on hybrid or eco-car
  fuel economy (any result where the hybrid is an option or the keep baseline is a new
  ECO Sticker car), and label which gap case each result uses.
- First replacement may happen in any year of the horizon (2026-2037 under (a); through
  T + L - 1 under (b)); P28 updated. Report whether the optimum lands in the near-term
  window 2026-2030.
- eta is constant over a car's life. P67 model-year gain applies to every new car type
  (gasoline, hybrid, EV) at the same rate, including the Dolphin bought in year s in the
  individual model; base case 0%. Compounded from base model year 2026:
  (1 - gain)^(model_year - 2026).
- P57 convention: m(a) is km in the car's a-th year, so a car with `age` completed years
  at the start of year t drives m(age + 1).
- Real-world gap (P58) is applied by incumbent tag: ECO Sticker cars (P25, P62) always get
  the scenario gap; fleet average (P60) only with the sensitivity flag; older car (P61)
  never.
- No battery or efficiency degradation (see Limitations).
- Incumbent fuel economy constant with age, following Kim et al. (2003): CO2 per mile
  barely changes with age.
- P19 is treated as the 2025 Thai grid (Thai path ratios are relative to 2025).

## Fleet model decisions (Luke, 2026-11-15)

- Fixed fleet size: N = P74 = 8,661,292 in every year: end-2025 DLT รย.1 private cars up to
  7 seats, excluding diesel (small-car scope, Luke 2026-11-15). No fleet growth. New sales
  each year = retirements.
- Survival: logistic S(a) above, max age P80 (60). a = completed years at year end (DLT snapshot
  convention); S(a) = share of a cohort sold in y still registered at the end of y + a.
- Calibration (scripts/calibrate_survival.py, thesis.fleet.rebuild/fit_survival): rebuild
  the single-age stock year by year from 1989. 1989: steady state (1989 total spread over
  ages in proportion to S(a)). Each later year: age cohorts by s(a); new cars = registered
  total - survivors; if survivors exceed the total (2004, fleet -8.7%), new cars = 0 and
  survivors are scaled down to the total. 2020-2025 use the snapshot totals (2024 snapshot
  is 120,591 below the cumulative file). Fit L and beta by least squares on the 14 age-band
  shares (unspecified excluded) of all six snapshots 2020-2025. Result: L = 29.09,
  beta = 0.3433; RMSE 0.44 pp, max error 1.9 pp (>20 band, 2025); rebuilt 2025 mean age
  11.0; S(20) = 0.96, S(25) = 0.80, S(30) = 0.42. Sensitivity: L = 20 with fitted beta
  (fits the snapshots poorly: RMSE 2.6 pp; retires ~5% of the fleet a year vs ~1-1.3%
  observed removals).
- Starting fleet (end 2025): the 2025 snapshot by age; the 11-15, 16-20 and >20 bands are
  split into single ages by the rebuilt 2025 distribution.
- Starting fleet by fuel (default; `fleet.starting_fleet_by_type`): totals by type from
  fuel_stock_2025 (รย.1), fuel columns mapped by `dlt_data.FUEL_MAP` (gasoline = เบนซิน
  plus gas/blend columns; hybrid = เบนซิน-ไฟฟ้า; ev = ไฟฟ้า; phev = gasoline plug-ins).
  Every diesel column (ดีเซล, ดีเซล-ไฟฟ้า, diesel plug-ins, LPGและดีเซล, CNG-ดีเซล, ...) is
  labeled "diesel" and dropped. The allocation runs over all types including diesel
  (unspecified spread in proportion over all of them; ages 0-4 split by that year's
  fuel_newreg mix; each type's remaining cars to ages 5+ in proportion to each age's
  count), then the diesel cars are removed: total = P74. (Spreading unspecified only over
  the non-diesel types would give 8,662,199, 907 more.) End 2025: gasoline 7.73 M,
  hybrid 0.58 M, EV 0.27 M, plug-in 0.08 M. Uniform start_shares remain an option.
- Existing cars: production not counted (built before the window); no P67 gain.
  existing_gasoline = P60 (basis unclear: P58 gap only with fleet_gap_sensitivity);
  existing_hybrid = P25 + gap; existing_ev = Dolphin; existing_phev = P25 + gap
  (placeholder, not a new-car choice).
- Individual-model incumbents: older gasoline car (P61), fleet-average gasoline (P60),
  Honda City (P25). New-car options everywhere: Dolphin-class EV (China- or Thai-built),
  Honda City hybrid (P25 + P48), gasoline eco car (P62 + P47).
- Planner baseline: the 2025 registration mix with diesel removed and the rest rescaled to
  1 (gasoline 32.9%, hybrid 33.5% + plug-in 4.5% counted as hybrid, EV 29.2%).
- Each cohort keeps its type and model-year efficiency (P67, model year = y - a).
- Calendar-year accounting (aggregate model only): production counted in the year built;
  driving = end-of-year stock x m(a + 1) x g/km of type k (grid of year y for EVs; P58 gap
  rules). This REPLACES end-of-horizon options (a)/(b) in the aggregate model; the
  individual model keeps (a)/(b).
- Windows (P81, updated 11/16/2026): 2026-2037 are the headline decision years reported.
  Every later cohort is chosen separately by the same rule (AfterDecision OPTIMIZE,
  default); the old rule repeating the 2037 mix is removed. A fixed mix after 2037
  (AfterDecision FIXED) is a visible option. A constant mix such as the 2025-mix baseline
  applies in every window year. Accounting
  window 2026-2080 by default (both grids frozen at 2037 values after 2037); the planner's
  choices are made on it. From the same simulation the 2026-2050 total is reported as the
  policy-relevant total (`FleetResult.reporting_total`; `totals()` labels both). Window
  ends 2050 and 2055 are sensitivities showing the truncation effect. Every output labels
  which total it is.
- Planner's solution (`aggregate.optimal_mix`, used by `fleet_plan` with mix=None): without
  learning by doing the problem is separable by year. Survival is the same for every type,
  so sales do not depend on the mix, and every cohort's sales (2026-2080) go to the type
  with the lowest emissions over the rest of the window: production in the year built
  plus survival-weighted driving in each window year (`cohort_cost`, `best_type`). It
  never calls the per-car Lambda, but because P57 is 0 km from age 30, the 2080 window
  holds all driving of every cohort to 2050, so cohort_cost equals the survival-weighted
  Lambda there. Grids are frozen after 2037, so cohorts 2038-2050 match the better car on
  the 2037 grid; cohorts in the last ~10-20 years before 2080 are truncated and switch
  back to the hybrid (window artifact; it barely affects 2026-2050). Choices: gasoline,
  hybrid, EV. Tests: never worse than all-gasoline/hybrid/EV; first EV year = the
  survival-weighted per-car crossover for every grid, alpha 0/0.5/1 and gap case, with no
  exceptions (Base grid, 20% gap, alpha 0.5: both 2037).

## Limitations (to state in the thesis)

- No battery or efficiency degradation: ICCT (2025, p. 4) and Ren et al. (2023) find
  batteries outlast vehicle lives.
- P19 is a 2022-2024 average used as the 2025 Thai grid anchor. It likely overstates 2025
  intensity slightly, which is conservative: it understates EV benefits.
- After 2037, both the Thai and Chinese grids are held flat at their 2037 levels (through
  T + L - 1 under option b). Conservative against the EV: further decarbonization after
  2037 is ignored, for use-phase charging and for production.
- Fleet survival is calibrated on REGISTERED cars, not cars on the road: DLT registrations
  lapse late or never for scrapped cars, so L = 29 is likely an upper bound on true
  service life (hence the L = 20 sensitivity).
- The logistic misses small early losses: the direct cohort check gives annual survival
  about 0.995 at ages 1-10 (about 0.5%/yr lost, with a dip near 0.988 at age 4), while the
  fitted logistic gives 0.9996-1.0000 there.
- The 2004 drop in the registered fleet (-8.7%, probably a records cleanup) is absorbed by
  scaling survivors down proportionally in that year.
- The 1989 starting age structure is assumed to be in steady state.
- Plug-in hybrids (about 81,000 cars, 0.9% of the small-car fleet) are an incumbent type only, not a
  new-car choice, and use the hybrid's (P25) per-km emissions as a PLACEHOLDER: no PHEV
  consumption or electric-driving share is in the register yet.
- Excluding diesel is a proxy for the small-car segment: it keeps some larger gasoline
  vehicles (gasoline SUVs and large sedans) and drops the few small diesels (e.g. Mazda 2
  diesel). Could be refined with DLT new registrations by make and model.
- The survival curve (P71, P72) was calibrated on all private passenger cars (รย.1,
  diesel included) but is applied to the small-car (non-diesel) fleet.
- P57 mileage reaches 0 km at about age 30.6, so registered cars aged 30 and over drive
  nothing in the model (up to 9% of the small-car fleet in some years). This is read as
  "registered but no longer driven", consistent with P71 likely overstating on-road life.
  No positive mileage floor is applied (Luke's decision, 11/16/2026); the line is only
  kept from going negative, with a warning.
- Calendar-year accounting truncates the driving of late cohorts at the window end while
  their production is counted in full in the year built, which tilts late choices against
  the EV. The 2080 window removes this for every cohort to 2050; cohorts close to 2080
  are still truncated and the planner gives them hybrids (2050/2055 window sensitivities
  show the effect on totals).

## Boundary decisions (do not change without asking Luke)

- Use P23 (fossil-only E20 combustion) + P24 for well-to-wheel. The old entry-28 factor
  (2.0518) included biogenic ethanol CO2 and would double-count with P24.
- Grid paths are used as RATIOS applied to the anchors, never as absolute levels
  (IEA values are direct CO2; anchors are lifecycle).
- Never average P10 and P15. Never scale P15 by alpha or the Chinese grid.
- For 2037 Thai storage scenarios, generation excludes storage discharge (already in csv).
- Incumbent production emissions are sunk in the individual model.
- Main Thai grid case: VRE Plus variant that meets EGAT targets (P54); P21, P22, P55 are
  sensitivities. China reference: IEA Stated Policies; slow: Current Policies;
  fast: 1.5C pathway (bound); policy_floor: extra-conservative sensitivity.

## Open decisions (build switches; do not pick silently)

- End-of-horizon treatment (individual model only; the aggregate model now uses
  calendar-year accounting): (a) or (b), both built (see Modeling decisions); (a) default.
  Pending Professor Stock. Thai grid paths stop at 2037; beyond that, default is holding
  2037 flat (visible option).
- Dolphin high consumption case: P06 highway (24.1) is the candidate; cold case P05 is
  not used.
- Which incumbent set is shown in headline results.

## Tests the code must pass

- P10: 6.5 + 60.48 x 69 / 1000 = 10.673 t.  P15: 11.88 t.
- Dolphin on today's Thai grid: 19.3 / 100 x 0.5562 x 1000 = 107.35 g/km.
- E20 well-to-wheel: 1.7881 + 0.3742 = 2.1623 kg/L. (Was 2.1266 with the earlier P23
  of 1.7524; P23 now uses TGO's on-road E20 entry.)
- Honda City well-to-wheel at face value: 77.78 g/km (P26, rounded 77.8). Break-even
  real-world gap: 38.0% (P59).
- Older car (10 km/L): 216.23 g/km; constant-grid payback = 10,673,120 / (216.23 - 107.35)
  = about 98,030 km. (Earlier figures of about 101,350 and 109,000 km are superseded.)
- Honda City, today's grid, face value: no payback ever.
- A flat grid path and flat mileage must reproduce the constant-grid answers exactly.
- The fleet model with no links between years must reproduce the single-car crossover
  year: with the long window (2080) and no gap, the planner's first EV year equals the
  survival-weighted per-car crossover; with every car living exactly L years and a window
  covering every whole life, its choices match the fixed-life Lambda.
- Survival-weighted Lambda with flat km and a flat grid = M + km x g/km x sum S(a).
- N = P74 = 8,661,292: รย.1 by-fuel allocation minus every diesel column.
- DLT: 2025 รย.1 total = 12,522,390; 2025 "<1 year" = 500,764; 2025 new registrations =
  506,439, within about 1.2% of the "<1 year" count.
- Survival: S(0) = 1; S non-increasing; every s(a) in [0, 1]. Calibration recovers known
  L and beta from synthetic data generated with them.
- Fleet: size = N every year; new sales = retirements; a fleet in its steady-state age
  distribution reproduces itself after one year.
- If every car lives exactly L years and the window covers every whole life, calendar-year
  accounting equals the sum of per-car lifetime emissions.
- Campbell and Geyer (2026) US check: retiring an average SUV at year 2 gives about a 3-year
  carbon payback; retiring a class-leading hybrid is near zero benefit above about
  400 kg CO2/MWh grid intensity (loose check; their inputs differ).
  Only the hybrid-threshold half runs (now about 403 g/kWh). The SUV half is skipped on
  purpose: its inputs are in the paper's supplementary materials, which we do not have.

## Project layout

    README.md                 overview for readers (advisor); this file is the design log
    data/README.md            every data file: columns, sources, how it is read
    data/register.csv, data/sources.csv, data/grid_paths.csv
    data/raw/dlt/             DLT registration files (stock, age snapshots, new cars)
    src/thesis/dlt_data.py    load DLT รย.1 stock, age bands, new registrations
    src/thesis/fleet.py       survival curve, age rebuild and calibration, fleet stock model
    src/thesis/params.py      load register, look up by ID
    src/thesis/scenarios.py   text-cell cases from the register (cited by ID), build switches
    src/thesis/grids.py       grid intensity by country, scenario, year
    src/thesis/vehicles.py    per-km and production emissions by car
    src/thesis/individual.py  payback; dynamic program for replacement timing
    src/thesis/aggregate.py   Lambda_k(t), crossover year, calendar-year fleet accounting
    src/thesis/costs.py       economics layer (later)
    tests/                    pytest, values above
    scripts/                  one script per thesis figure or table; each saves a PNG and
                              CSV to outputs/ and prints its key numbers
      calibrate_survival.py   refits L and beta, compares with P71/P72
      fleet_retirements.py    retirements per year, fitted and L = 20 survival
      crossover_by_grid.py    per-car crossover (EV vs hybrid, EV vs eco car), every Thai
                              grid x gap case, alpha 0/0.5/1
      planner_mix.py          planner's mix by year (decided on 2026-2080) and fleet
                              emissions (2026-2050 and 2026-2080 totals) vs keeping the
                              2025 registration mix without diesel (plug-ins as hybrids)
      threshold_maps.py       alpha x delta_other maps, Thai-built minus China-built
      individual_by_age.py    individual DP across incumbent ages 0..L-1, options (a)/(b)
      sensitivities.py        L = 20 survival, windows 2050/2055/2080, per-car survival
                              vs fixed 16/20-year lives
      _figs.py                shared style (fixed color per car type)
    outputs/                  generated figures and tables (committed; rerun scripts to refresh)
    app/                      Streamlit interface (later, not yet created; calls src functions only)

Commands: `uv run pytest` to test; `uv run python scripts/<name>.py` for figures.
Build order: params -> grids -> vehicles -> individual -> dlt_data -> fleet -> aggregate -> costs -> app.
Keep model code free of plotting and UI code so the Streamlit app can reuse it.

## Reference reading behind the design

Kim, Keoleian, Grande, Bean (2003) ES&T (dynamic program); Campbell and Geyer (2026) Science
(retiring working cars; thresholds); Ren et al. (2023) Nat. Comms (break-even time, new vs new);
Montoya-Torres et al. (2023) J. Clean. Prod. (break-even, not a true optimum);
ICCT Negri and Bieker (2025) (EU life-cycle benchmarks). Full sources in data/sources.csv.
