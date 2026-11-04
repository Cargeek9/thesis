# Data

Expected files (not yet added):

- `register.csv`  — exported Parameters tab; one row per parameter ID (P01, P02, ...).
- `sources.csv`   — full citations behind the register.
- `grid_paths.csv` — one row per country, scenario, year with `ratio` relative to
  `base_year`; multiply by the anchor (`anchor_id`: P16 China, P19 Thailand).

All model inputs are read from these files. Nothing is hardcoded in `src/`.
