# Example output (real, not synthetic)

A handful of real rendered images, bundled to illustrate this pipeline's
output format without requiring Earth Engine access or a full run. These
are a small subset of real outputs, not a reproducible demo — see the
top-level README's "System requirements" section for why this pipeline
has no offline demo.

- `images/integrated_black/` — the satellite + building/road overlay
  composite (the style used as model input throughout this project), for
  3 grid cells in a Ghanaian city.
- `images/street_building/` — the street/building-only rendering style
  for the same 3 grid cells.
- `annotation_pair/` — one real anchor-comparison pair from the
  similarity-annotation dataset: `img1_Sfax_TUN_0077_003673_0.png`
  (Sfax, Tunisia) compared against `img2_Maun_BWA_0013_001015_3.png`
  (Maun, Botswana).

Filenames follow `{City}_{Country}_{CityIndex}_{GridID}_{variant}.png`.
