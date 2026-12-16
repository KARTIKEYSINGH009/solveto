# DrivAerML dataset splits

This directory provides deterministic train/validation/test splits for the
[DrivAerML](https://huggingface.co/datasets/neashton/drivaerml) dataset. The
authoritative assignments are stored in [`manifest.json`](manifest.json) as a
flat JSON object whose keys follow the pattern
`{split_name}_{train,val,test}`. Each value is a numerically sorted list of
case identifiers matching the top-level `run_N` directories.

DrivAerML contains 500 vehicle geometry variants at a fixed operating
condition. The public force and moment table contains 484 runs. The 16
unavailable or held-back cases are excluded from all published split
assignments:

`run_167`, `run_211`, `run_218`, `run_221`, `run_248`, `run_282`,
`run_291`, `run_295`, `run_316`, `run_325`, `run_329`, `run_364`,
`run_370`, `run_376`, `run_403`, and `run_473`.

## Splits at a glance

| Split | Type | Train | Validation | Test | Intended evaluation |
|---|---:|---:|---:|---:|---|
| `full` | In-distribution | 400 | 34 | 50 | Seed-42 public baseline |
| `medium` | In-distribution | 133 | 34 | 50 | Intermediate data efficiency |
| `scarce` | In-distribution | 67 | 34 | 50 | Low-data evaluation |
| `super_scarce` | In-distribution | 11 | 34 | 50 | Extreme low-data evaluation |
| `geometry` | OOD | 339 | 48 | 97 | STL-surface geometry extrapolation |
| `high_drag` | OOD | 339 | 48 | 97 | High-drag extrapolation |
| `low_drag` | OOD | 339 | 48 | 97 | Low-drag extrapolation |
| `rear_separation` | OOD | 339 | 48 | 97 | Image-derived wake and rear-separation extrapolation |

The data-efficiency training sets form a strict nested sequence:

`super_scarce_train ⊂ scarce_train ⊂ medium_train ⊂ full_train`

They use the same validation and test sets. For each out-of-distribution (OOD)
split, validation is sampled from the training-side population rather than the
extreme test region.

## Selecting a split

- Use `full` for a standard baseline or compatibility with the public
  DrivAerML split used in Noether.
- Compare `super_scarce`, `scarce`, `medium`, and `full` for a
  controlled data-efficiency study.
- Use `geometry` to assess extrapolation to surface geometries that are
  locally isolated from the training population.
- Use `high_drag` or `low_drag` to assess extrapolation to an extreme
  integrated-force regime.
- Use `rear_separation` to assess extrapolation in an image-derived
  low-speed wake and rear-separation regime.

Validation data may be used for model and hyperparameter selection. Test data
should be reserved for final evaluation and should not inform normalization,
feature design, or visual inspection-driven iteration.

## Using the committed manifest

Normal benchmark use requires only the committed manifest; split regeneration
is not required.

```python
import json
from pathlib import Path

manifest = json.loads(Path("splits/manifest.json").read_text())

train_ids = manifest["geometry_train"]
val_ids = manifest["geometry_val"]
test_ids = manifest["geometry_test"]
```

Change the `geometry` prefix to `full`, `medium`, `scarce`,
`super_scarce`, `high_drag`, `low_drag`, or `rear_separation` to select
another split.

To download only these split artifacts:

```bash
hf download neashton/drivaerml \
  --repo-type dataset \
  --include "splits/**" \
  --local-dir ./drivaerml
```

## Construction principles

1. **Stable public baseline.** The `full` split preserves the established
   seed-42 random public assignment.
2. **In-distribution validation.** OOD validation cases come from the
   training-side population.
3. **Nested data-efficiency subsets.** Smaller training sets are strict
   subsets of larger ones, with validation and test held fixed.
4. **Direct geometry comparison.** The geometry OOD score is derived from
   sampled STL surfaces rather than geometry parameters alone.
5. **Dataset-defined physical quantities.** Drag-regime splits use the
   published force and moment table.
6. **Flow-structure information.** The rear-separation split uses fixed
   flow-image diagnostics rather than an integrated coefficient.
7. **Determinism and auditability.** The manifest, source metrics, generation
   code, figures, and a PDF methods report are committed together.

## Split definitions

### `full`

The baseline is a seeded random split over run identifiers rather than a
physics-stratified split. It constructs `torch.randperm(500)` with seed 42,
shifts the identifiers to `1..500`, removes the 16 unavailable cases, assigns
the first 400 public identifiers to training, the next 50 to test, and the
remaining 34 to validation. Identifiers are sorted before being written to the
manifest.

These assignments match the public
[`DrivAerMLDefaultSplitIDs`](https://github.com/Emmi-AI/noether/blob/main/src/noether/data/datasets/cfd/caeml/drivaerml/split.py)
implementation in Noether.

### `medium`, `scarce`, and `super_scarce`

These splits retain the `full` validation and test sets but reduce the
training population to 133, 67, and 11 cases, respectively. A greedy max-min
selection in standardized force and geometry-parameter space produces a
single nested ordering. The features are `cd`, `cl`, `cs`, and the public
geometry parameters.

### `geometry`

The geometry OOD split uses [`chamfer_metrics.csv`](chamfer_metrics.csv).
Each public STL surface was sampled with 10,000 points using seed 42, without
recentering, with global median bounding-box scaling. Pairwise surface
difference is measured using symmetric Chamfer RMS distance.

For run \(i\), the OOD score is the mean distance to its ten nearest
neighbouring public geometries:

```text
geometry_score_i = mean_10_nearest_neighbors(chamfer_distance_i)
```

The top 20% by local-isolation score form the test set. Validation is a
deterministic sample from the remaining training-side population:

```text
geometry_test  = top_20_percent(geometry_score)
geometry_pool  = public_runs - geometry_test
geometry_val   = deterministic_sample(geometry_pool, round(0.125 * len(geometry_pool)))
geometry_train = geometry_pool - geometry_val
```

![Force and geometry split diagnostics](force_regimes.png)

![Examples from the geometry split](geometry_split_examples.png)

### `high_drag` and `low_drag`

These splits rank public cases by drag coefficient `cd` from
`force_mom_all.csv`. The `high_drag` split holds out the highest 20%; the
`low_drag` split holds out the lowest 20%. In each case, validation is sampled
from the complementary training-side population.

### `rear_separation`

The rear-separation split uses [`image_metrics.csv`](image_metrics.csv) to
characterize low-speed wake and rear-separation extent. The score combines:

- 60% centreline low-speed wake area from the `y=0` normalized
  velocity-magnitude image; and
- 40% mean low-speed area from seven near-rear `xNormal` images at positions
  `p43000` through `p55000`.

The highest-scoring 20% of public runs form the test set. Validation is sampled
from the remaining training-side population. The metrics CSV records whether
each value was observed or imputed; the committed table contains observed
scores for all 484 public runs.

![Rear-separation score and drag distributions](image_regimes.png)

![Examples from the image-derived split](image_split_examples.png)

## Reproducibility

The committed [`manifest.json`](manifest.json) is the source of truth. The
following procedure is provided to audit the construction or regenerate the
artifacts.

Install the lightweight generation and plotting dependencies:

```bash
python3 -m pip install numpy matplotlib pillow
```

From the dataset repository root, download the two aggregate source tables and
regenerate the manifest and diagnostic plots:

```bash
python3 splits/download_hf_inputs.py --output-dir data
python3 splits/generate_splits.py
python3 splits/visualize_flow_regimes.py
python3 splits/visualize_image_regimes.py
```

The commands above use the committed Chamfer and rear-separation metrics.
Download the selected source images to recreate the example figures:

```bash
python3 splits/download_hf_inputs.py --output-dir data --include-report-images
python3 splits/visualize_geometry_examples.py
python3 splits/visualize_split_examples.py
```

Rebuild the PDF report with:

```bash
latexmk -pdf -cd splits/README.tex
```

For an existing dataset checkout in another location, set
`DRIVAERML_DATA_ROOT` to the directory containing `force_mom_all.csv` and
`geo_parameters_all.csv`. If the source PNGs are elsewhere, set
`DRIVAERML_IMAGE_ROOT` to the directory containing `run_*/images/`.

To recompute the rear-separation metrics from the source images:

```bash
python3 splits/download_hf_inputs.py --output-dir data --include-image-score-pngs
python3 splits/generate_splits.py
```

Full STL-based Chamfer recomputation additionally requires SciPy and trimesh:

```bash
python3 -m pip install numpy scipy trimesh
python3 splits/download_hf_inputs.py \
  --output-dir /tmp/drivaerml_inputs \
  --include-stls
python3 splits/compute_chamfer_splits.py \
  --data-root /tmp/drivaerml_inputs \
  --output-dir /tmp/drivaerml_chamfer \
  --samples 10000 \
  --workers 16 \
  --base-manifest splits/manifest.json
cp /tmp/drivaerml_chamfer/chamfer_metrics.csv splits/chamfer_metrics.csv
```

The STL download and all-pairs Chamfer calculation are substantially more
expensive than normal manifest use and are not required to use the published
splits.

## Manifest format

```json
{
  "full_train": ["run_1", "run_2"],
  "full_val": ["run_4"],
  "full_test": ["run_11"],
  "geometry_train": ["run_1"],
  "geometry_val": ["run_4"],
  "geometry_test": ["run_65"]
}
```

The abbreviated example above illustrates the schema only. The committed
manifest contains the complete case lists for all eight split families.

## Supporting files

- [`README.pdf`](README.pdf): typeset methods report.
- [`README.tex`](README.tex): LaTeX source for the report.
- [`chamfer_metrics.csv`](chamfer_metrics.csv): STL-surface geometry scores.
- [`image_metrics.csv`](image_metrics.csv): rear-separation scores and
  observation flags.
- [`generate_splits.py`](generate_splits.py): deterministic manifest
  generator and validation logic.
- [`compute_chamfer_splits.py`](compute_chamfer_splits.py): standalone
  STL-surface metric generator.
- [`download_hf_inputs.py`](download_hf_inputs.py): selective source-data
  downloader.
- `visualize_*.py`: diagnostic and example-figure generators.

## References

- N. Ashton et al., “DrivAerML: High-Fidelity Computational Fluid Dynamics
  Dataset for Road-Car External Aerodynamics,” 2024.
  [arXiv:2408.11969](https://arxiv.org/abs/2408.11969).
- [DrivAerML dataset](https://huggingface.co/datasets/neashton/drivaerml).
- [Noether DrivAerML split implementation](https://github.com/Emmi-AI/noether/blob/main/src/noether/data/datasets/cfd/caeml/drivaerml/split.py).
