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

## Model equations

Individual emissions of pathway p with replacement in year s (t0 = 2026, horizon T = 2037):

    E_p(s) = sum_{t<s} d_t * e_I,t  +  M_p(s)  +  sum_{t>=s} d_t * eta_t * g_TH(t)

- d_t: km driven in year t (age-dependent, P57); e_I,t: incumbent g/km (well-to-wheel);
  eta_t: Dolphin kWh/km (P03); g_TH(t): Thai grid intensity (P19 x grid path ratio).
- Production, China-built:  M_CN(s) = M0 * [(1 - alpha) + alpha * g_CN(s) / g_CN(t0)]
- Production, Thai-built:   M_TH(s) = M0 * [(1 - alpha) + alpha * g_TH(s) / g_CN(t0)] + delta_other
- alpha (electricity share of production emissions) and delta_other are threshold
  parameters swept over ranges, not point estimates.
- Individual model formal structure: Kim et al. (2003) dynamic program, adapted so the first
  car's production emissions are sunk and replacements can be EVs or hybrids:
      f(i) = min_x [ u(i, x) + f(i + x) ],  f(i) = 0 for i > N
- Aggregate: lifetime emissions of a new car of type k bought in year t, Lambda_k(t), with
  model-year efficiency changes (P67); crossover = first t with Lambda_EV(t) < Lambda_HEV(t).
  Fleet version: fixed fleet size, set number of retirements per year, choose replacement mix.
  With nothing linking years it must reproduce the crossover; learning by doing links years.

## Data: never hardcode numbers

- Every input comes from `data/register.csv` (exported Parameters tab), looked up by ID.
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
  - Fuel: P23 E20 combustion, fossil only, 1.7524 kg/L; P24 E20 upstream 0.3742 kg/L.
  - Incumbents: P25 Honda City e:HEV 27.8 km/L; P60 fleet average 7.86 L/100 km;
    P61 older car 10 km/L; P62 new eco car 23.3 km/L. P58 real-world gap cases.
  - Driving: P57 mileage by age m(a) = 20,991.61 - 685.22a km/yr; P27 flat cases (sensitivity).
  - New-car production (aggregate): P47 gasoline 7.2 t; P48 hybrid 7.2 t (ICCT assumption).
  - Scenario rows: P64 battery range; P66 service life 16 or 20 yr; P67 efficiency gain;
    P68 resale displacement factor D; P65 China path cases.
  - Threshold parameters: P69 alpha, 0 to 1 step 0.05; P70 delta_other, -2 to +2 t CO2e
    step 0.1. Swept and reported as threshold maps, not point results. (P29 and P30,
    the older alpha and delta_other rows, were deleted from the register.)

## Modeling decisions (Luke, 2026-11-04)

- Units: code works in grams of CO2e and per-km consumption; params.py converts on load.
- Incumbent age in t0 is an input: sweep 0 to 20, default 10 for headline examples
  (average Thai passenger car is over 10 years old).
- P57 mileage is floored at 0 km, with a warning whenever the floor is hit (linear curve
  extrapolated there).
- Base case: annual km follow the incumbent's age path in every pathway (household driving
  is the same whether or not it replaces). Switch: "rebound" sensitivity, where mileage
  resets to the new car's age after replacement.
- End-of-horizon: build both (a) and (b); (a) is the default for now.
- eta is constant over a car's life. P67 model-year gain applies to every new car,
  including the Dolphin bought in year s in the individual model; base case 0%.
- No battery or efficiency degradation (see Limitations).
- Incumbent fuel economy constant with age, following Kim et al. (2003): CO2 per mile
  barely changes with age.
- P19 is treated as the 2025 Thai grid (Thai path ratios are relative to 2025).

## Limitations (to state in the thesis)

- No battery or efficiency degradation: ICCT (2025, p. 4) and Ren et al. (2023) find
  batteries outlast vehicle lives.
- P19 is a 2022-2024 average used as the 2025 Thai grid anchor. It likely overstates 2025
  intensity slightly, which is conservative: it understates EV benefits.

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

- End-of-horizon treatment: (a) spread production emissions over vehicle life and count only
  years inside the horizon, or (b) extend the horizon to each car's full life. Pending
  Professor Stock. Thai grid paths stop at 2037; beyond that, default is holding 2037 flat
  (make this a visible option).
- Dolphin high consumption case: P06 highway (24.1) is the candidate; cold case P05 is
  not used.
- Which incumbent set is shown in headline results.

## Tests the code must pass

- P10: 6.5 + 60.48 x 69 / 1000 = 10.673 t.  P15: 11.88 t.
- Dolphin on today's Thai grid: 19.3 / 100 x 0.5562 x 1000 = 107.35 g/km.
- E20 well-to-wheel: 1.7524 + 0.3742 = 2.1266 kg/L.
- Honda City well-to-wheel at face value: 76.50 g/km (P26). Break-even real-world gap: 40.3% (P59).
- Older car (10 km/L): 212.66 g/km; constant-grid payback = 10,673,120 / (212.66 - 107.35)
  = about 101,350 km. (The older figure of about 109,000 km used tailpipe-only P23; superseded.)
- Honda City, today's grid, face value: no payback ever.
- A flat grid path and flat mileage must reproduce the constant-grid answers exactly.
- The fleet model with no links between years must reproduce the single-car crossover year.
- Campbell and Geyer (2026) US check: retiring an average SUV at year 2 gives about a 3-year
  carbon payback; retiring a class-leading hybrid is near zero benefit above about
  400 kg CO2/MWh grid intensity (loose check; their inputs differ).

## Project layout

    data/register.csv, data/sources.csv, data/grid_paths.csv
    src/thesis/params.py      load register, look up by ID
    src/thesis/grids.py       grid intensity by country, scenario, year
    src/thesis/vehicles.py    per-km and production emissions by car
    src/thesis/individual.py  payback; dynamic program for replacement timing
    src/thesis/aggregate.py   Lambda_k(t), crossover year, fleet model
    src/thesis/costs.py       economics layer (later)
    tests/                    pytest, values above
    scripts/                  one script per thesis figure or table
    app/                      Streamlit interface (later; calls src functions only)
    docs/                     proposal, ChatGPT handoff

Commands: `uv run pytest` to test; `uv run python scripts/<name>.py` for figures.
Build order: params -> grids -> vehicles -> individual -> aggregate -> costs -> app.
Keep model code free of plotting and UI code so the Streamlit app can reuse it.

## Reference reading behind the design

Kim, Keoleian, Grande, Bean (2003) ES&T (dynamic program); Campbell and Geyer (2026) Science
(retiring working cars; thresholds); Ren et al. (2023) Nat. Comms (break-even time, new vs new);
Montoya-Torres et al. (2023) J. Clean. Prod. (break-even, not a true optimum);
ICCT Negri and Bieker (2025) (EU life-cycle benchmarks). Full sources in data/sources.csv.
