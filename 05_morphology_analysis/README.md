# Africa Morphology Analysis

Downstream analysis of the continent-scale African urban morphology
embedding: builds a data-driven typology of urban form, and analyses how
that typology is organised across space, city size, and position within
individual cities.

## Contents

- [`01_typology_construction/`](01_typology_construction/) — hierarchical
  clustering of the embeddings into k = 17 morphological types, the
  materials supporting that choice of k, and the resulting types'
  distinguishing features.
- [`02_regional_structure/`](02_regional_structure/) — how the 17 types
  combine at the city scale, communities of cities with similar
  composition and spatial configuration, and their relationship to
  climate, socioeconomic, and colonial-history context.
- [`03_urban_hierarchy/`](03_urban_hierarchy/) — how morphological
  composition and spatial organisation scale with city population.
- [`04_center_periphery/`](04_center_periphery/) — the radial transition
  in urban form from each city's centre to its edge, and how that
  transition differs across city-size tiers.

## Pipeline order

```
01_typology_construction/  ──type labels──►  02_regional_structure/
                                    │                    │
                                    ▼                    ▼
                          03_urban_hierarchy/  ──►  04_center_periphery/
```

`03_urban_hierarchy/` and `04_center_periphery/` both draw on
`02_regional_structure/`'s community labels and population covariates;
`04_center_periphery/`'s `extended/` submodule also draws on
`03_urban_hierarchy/`'s population-size tiers. See each module's README
for the exact file-level dependencies.

## System requirements

- **Tested on:** Ubuntu 24.04 LTS (kernel 6.8), x86_64.
- **Python:** 3.10 (pinned in `environment.yml`); verified against Python
  3.10.19 with `statsmodels==0.14.6`, `pandas==2.3.3`, `numpy==2.2.5`,
  `scipy==1.15.3`. Other modules in this pipeline use their own,
  independently versioned environments — see each module's
  `environment.yml`; versions are not forced to match across modules.
- **Hardware:** no GPU required for this module (regression, clustering,
  and figure generation only; CPU-only). 16 GB RAM is sufficient for the
  full continent-scale run (~7,800 cities, ~1,000,000 grid cells); the
  `reproduction_data/` demo (below) runs comfortably on 4 GB RAM. Disk:
  under 1 GB for inputs/outputs at this stage (the upstream embedding
  table and per-city SHP grids, described below, are larger and live
  outside this directory).
- GPU, if present, is only relevant to `../04_morphology_embedding/`
  (image-based training stages), not to this module.

## Installation

```bash
conda env create -f environment.yml
conda activate africa_morphology_analysis
```

Several dependencies (geopandas, rasterio, pyproj) rely on GDAL/GEOS/PROJ
system libraries, so the conda-forge environment above is recommended.
A pip-only install is possible via `requirements.txt` if your platform
has prebuilt wheels for those packages.

Some steps additionally require a Google Earth Engine project, for the
satellite-imagery rendering in `01_typology_construction/k_selection/`
(see `../03_morphology_imagery/`, which this step also depends on).

**Estimated install time:** 5–15 minutes on a typical desktop with a
broadband connection (dominated by conda/mamba dependency resolution and
the GDAL/GEOS/PROJ system libraries); not separately timed on a clean
machine, so treat this as an estimate rather than a benchmark.

## Demo

[`reproduction_data/`](reproduction_data/) bundles the small output
tables behind Supplementary Table S3, Supplementary Table S4, and the
Fig. 4c core/periphery regression — a few hundred KB in total, no
upstream data required. To check those numbers against the manuscript
without running the full pipeline:

```bash
python -c "
import pandas as pd
print(pd.read_csv('reproduction_data/scaling_regression.csv'))   # Table S3
print(pd.read_csv('reproduction_data/country_slopes.csv'))       # Table S4
print(pd.read_csv('reproduction_data/core_outer_divergence_regression.csv'))  # Fig. 4c
"
```

**Estimated run time:** a few seconds (reads three small CSVs; no
fitting involved) — not separately benchmarked. See
[`reproduction_data/README.md`](reproduction_data/README.md) for what
each file contains and which script produced it. Re-running
`03_urban_hierarchy/06_scaling_regression.py`,
`03_urban_hierarchy/03_country_slopes.py`, and
`04_center_periphery/extended/29_core_outer_divergence_mechanism.py`
against the full upstream data (see "Data requirements" below)
reproduces these same files from scratch.

## Data requirements

None of the following are bundled under this directory:

| Source | Used for |
|--------|----------|
| Continent-scale embedding table (`africa_embeddings.npz`, one row per GridID) — not produced by any script in this pipeline; see `../04_morphology_embedding/README.md`'s "Full-Africa outputs" section | Input to `01_typology_construction/` |
| Per-city cleaned morphology CSVs and SHP grid geometries, produced by `../02_morphology_metrics/` | Input throughout |
| Africa country boundary shapefile | Map figures in `02_regional_structure/community_detection/` |

By default, scripts look for these paths as sibling module directories
within this repository, e.g. `../02_morphology_metrics/outputs/...`. See
each module's README for the exact paths and environment-variable
overrides.

The embedding table is the one exception: the script that merges it
into a single continent-wide file is not included in this repository
(see `../04_morphology_embedding/README.md`). Once obtained, point
`AFRICA_EMBEDDINGS_PATH` at wherever you save it.

Override any other individual path with the corresponding environment
variable instead of editing the scripts: `AFRICA_CLEANED_CSV_ROOT`,
`AFRICA_SHP_CLEANED_ROOT`, `AFRICA_MORPHOLOGY_METRICS_DATA_ROOT`,
`AFRICA_MORPHOLOGY_IMAGERY_ROOT`, `AFRICA_BOUNDARY_SHP`,
`AFRICA_FONT_DIR` (an Arial-compatible font directory for the figure
scripts; not bundled for licensing reasons — falls back to the default
sans-serif font with a warning if unset).

See the manuscript's Methods and Supplementary Information for the full
analysis and construction details.

## License

Released under the [MIT License](../LICENSE) (see the repository root).
This does not extend to research data, including the small result
tables bundled in `reproduction_data/`.
