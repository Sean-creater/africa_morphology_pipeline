# Cleaning stage

The final QC/data-cleaning stage of the pipeline. Takes per-city hexagonal-
grid metric tables produced by the upstream grid-enrichment stage and turns
them into a verified, uniform-schema cleaned dataset, then rejoins the
cleaned attribute tables onto grid geometry to produce `SHP_cleaned/`.

Not every city's raw output reaches the full column schema by the same
route (some are missing height-derived metrics, road-network metrics, or
both). The scripts in this directory bring every city up to the common
schema and verify the result. All scripts take explicit CLI arguments for
input/output directories.

## Scripts and run order

1. `quality_summary.py` — per-city column-count inventory; its `n_cols`
   output feeds `derive_165_column_metrics.py`.
2. `derive_165_column_metrics.py` — adds the 7 height-derived columns for
   cities stuck at 165 columns.
3. `add_height_metrics.py` — adds the same 7 height-derived columns for a
   separate subset of cities stuck at 114 columns.
4. `recompute_ethiopia_population.py` — a one-off correction for
   Ethiopia's Pop2022 values; independent of the column-completion steps
   above.
5. `check_wsf3d_coverage.py` / `check_lc_lcf_shannon.py` — flag cities
   with degenerate (all-zero/all-NaN) height or land-cover columns, for
   manual review/exclusion.
6. `check_col121_cities.py` — a manual-review QC gate confirming the
   col_121 tier (land cover, height, population, building morphology
   complete; road-network columns not yet added) is internally
   consistent, run against a city-inventory CSV rather than against the
   outputs of a specific upstream script.
7. `add_road_network_metrics.py` — adds the 51 road-network/connectivity
   columns, producing the final 172-column schema.
8. `verify_cleaned_output.py` — the pass/fail QC gate before SHP
   generation.
9. `full_qc_cleaned.py` — a more exhaustive QC audit, run on data that
   has already passed `verify_cleaned_output.py`.
10. `generate_col_mapping.py` — derives the CSV-to-SHP column-name
    mapping (not part of the per-city run order; a reference table
    regenerated only if the 172-column schema changes).
11. `csv_to_shp.py` — the final step: joins cleaned attribute tables onto
    grid geometry to produce `SHP_cleaned/`.

Steps 5-6 are manual-review QC checkpoints rather than strict code-level
dependencies of step 7; they flag cities for exclusion but do not gate
step 7's execution programmatically. See the manuscript's Methods and
Supplementary Information for the specific data-quality issues each step
addresses and the resulting exclusion counts.

## Reference/data files

Small, checked-in reference data used by these scripts lives in
`data/reference/` (relative to the repository root): a CSV-to-Shapefile
column-name mapping, a per-city tracking table, the list of cities excluded
for data-quality reasons, and the study-area boundary.
