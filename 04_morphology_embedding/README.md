# Africa Morphology Embedding

Produces a compact, continent-scale embedding of African urban morphology,
capturing perceptual similarity between neighborhoods, for downstream use
in constructing a data-driven typology of African urban form.

## Approach

A vision model, trained on urban imagery with expert similarity judgments
as supervision, produces the reference embedding space (the "teacher"
stage). A lightweight model is then trained to reproduce that embedding
space from morphology indicators alone (the "student" stage), so the
published embedding requires only tabular features at inference and can be
computed for every grid cell on the continent.

This teacher-student design was selected via an ablation comparing six
approaches to producing the embedding — see [Ablation](#ablation).

## System requirements

- **Tested on:** Ubuntu 24.04 LTS (kernel 6.8), x86_64.
- **Python:** 3.10+ (see `environment.yml`); verified against Python
  3.10.19 with `torch==2.5.1`, `torchvision==0.20.1`, `numpy==1.26.4`,
  `pandas==3.0.0`, `scipy==1.16.3`, `scikit-learn==1.8.0`,
  `pillow==12.1.0`.
- **Hardware:** A CUDA-capable GPU is required for the image-based
  teacher stages (`m3_frozen_vit`, `m4_finetuned_vit`); the
  indicator-based student stages and `eval_all_methods.py` (below) run
  on CPU. No specific GPU model is required; this project's own training
  runs do not depend on a particular CUDA compute capability.

## Installation

```bash
conda env create -f environment.yml
conda activate africa_morphology_embedding
# or: pip install -r requirements.txt
```

**Estimated install time:** 5–15 minutes on a typical desktop with a
broadband connection (dominated by conda/mamba dependency resolution
and the PyTorch/CUDA package download); not separately timed on a clean
machine, so treat this as an estimate rather than a benchmark.

PyTorch with CUDA is required for the image-based stages.

## Data requirements

Everything needed to reproduce the ablation ranking table is bundled in
this repository: morphology feature CSVs (`data/features/`), the
expert-annotation dataset (`data/annotations/`), the evaluation set and
ranking table (`data/reference/`), a small illustrative image subset
(`data/example/`), the trained checkpoints and embeddings, and a vendored,
pruned copy of the vision backbone (`backbone/dinov3/`; pretrained weights
are not bundled — see `DATA_PATHS.md`).

Images are produced by `../03_morphology_imagery/`. The full-Africa
morphological indicator table used to apply the trained model beyond
this repository's evaluation set is produced by `../02_morphology_metrics/`
and is not bundled here; see `DATA_PATHS.md`.

### Full-Africa outputs

The morphological indicator table and embeddings for all African grid
cells (**Continent-scale morphology and embedding data**) are a real
output of this project, but the script that merges the per-city `.npz`
files (produced by `methods/m6_triplet_distillation/extract_full_africa.py`)
into these two continent-wide tables is not included in this repository.

- `africa_morphology_indicators.parquet` — morphological indicator table, one row per grid cell.
- `africa_embeddings.npz` / `.parquet` — learned embedding table, one row per grid cell.

Both are joined on `GridID`, consistent with the hex-grid and
morphology-metrics modules, and cover the identical set of grid cells:
47 countries, 7,764 cities, 1,000,207 grid cells. These files will be
made publicly available upon publication — see the manuscript's Data
availability statement. See the manuscript's Methods and Supplementary
Information for construction and validation details.

Countries covered: Algeria, Angola, Benin, Botswana, Burkina Faso, Burundi,
Cameroon, Cape Verde, Central African Republic, Côte dIvoire, Democratic
Republic of the Congo, Egypt, Equatorial Guinea, Eritrea, Ethiopia, Gabon,
Gambia, Ghana, Guinea, Guinea-Bissau, Kenya, Lesotho, Liberia, Madagascar,
Malawi, Mauritania, Mauritius, Mozambique, Namibia, Niger, Nigeria,
Republic of Congo, Rwanda, Sao Tome and Principe, Senegal, Sierra Leone,
Somalia, South Africa, South Sudan, Sudan, Swaziland, Tanzania, Togo,
Tunisia, Uganda, Zambia, Zimbabwe.

The release is private, visible only to repository collaborators.

## Ablation

Six approaches to producing the embedding (`methods/`) were evaluated
against the same held-out expert pairwise-similarity judgments:
PCA on raw indicators, a supervised MLP on indicators, a frozen vision
backbone, a fine-tuned vision backbone (the teacher stage above), and two
distillation variants including the teacher-student design used
throughout this repository. Ranking table: `data/reference/final_ranking.csv`,
reproduced by `eval_all_methods.py`. See the manuscript's Methods and
Supplementary Information for each method's design and the evaluation
metrics used.

## Demo

```bash
python eval_all_methods.py
```

Runs entirely offline on the bundled evaluation data (`data/reference/`,
`data/features/`) — no GPU or network access required. **Expected
output:** the M1-M6 ranking table printed to the console and written to
`outputs/eval_results/final_ranking.csv`, matching the bundled
`data/reference/final_ranking.csv` byte-for-byte (verified). **Run
time:** under a minute on a standard desktop (measured; CPU-only).

## Usage

```bash
# Train and extract the teacher (image-based) embedding
python methods/m4_finetuned_vit/train_triplet.py
python methods/m4_finetuned_vit/extract_triplet.py

# Train and extract the student (indicator-based) embedding
python methods/m6_triplet_distillation/train.py
python methods/m6_triplet_distillation/extract.py

# Reproduce the ablation ranking table from the bundled outputs/
python eval_all_methods.py
```

See `methods/` for the remaining alternatives evaluated in the ablation.

## Repository layout

```
africa_morphology_embedding/
├── README.md, DATA_PATHS.md, environment.yml, requirements.txt, pyproject.toml
├── eval_all_methods.py
├── methods/                         # the teacher-student approach and five alternatives
├── shared/                          # shared path/dataset utilities
├── backbone/dinov3/                 # vendored, pruned vision backbone (weights not bundled)
├── data/
│   ├── annotations/                  # expert similarity-judgment dataset
│   ├── reference/                    # evaluation set + ablation ranking table
│   ├── features/                     # morphology feature CSVs
│   └── example/                      # illustrative images
└── outputs/                          # final checkpoints + embeddings
```

## Citation

If you use this embedding model, please also cite the
morphology-extraction pipeline, `../02_morphology_metrics/`, which
produces the indicator inputs used throughout.

## License

Released under the [MIT License](../LICENSE) (see the repository root).
This does not extend to research data, model checkpoints, or the
vendored `backbone/dinov3/` dependency, which carries Meta's own,
separate DINOv3 license (see `backbone/dinov3/LICENSE.md`) — a
non-MIT license with its own attribution and use conditions. Its
pretrained weights (not bundled with this repository) are subject to
the same license's terms. The `.pth` checkpoints bundled under
`outputs/` are this project's own trained models (student/projection
heads), not DINOv3 weights, and fall under the MIT terms above.
