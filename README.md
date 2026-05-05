# CurBench Graph Curriculum Experiments

This repository contains the CurBench graph curriculum learning code used for
MUTAG, NCI1, PROTEINS, and ogbg-molhiv experiments, plus the CSV result files
needed for reporting.

## Repository Contents

- `CurBench/curbench/` - core framework code.
- `CurBench/curbench/algorithms/difficulty_curriculum.py` - difficulty-based
  curriculum implementation.
- `CurBench/*_difficulty.csv` - graph difficulty score files.
- `difficulty_score/` - difficulty CSV generation utility for computing
  graph-level difficulty metrics (graphlet-based, clustering, diameter, entropy).
- `runs*/**/*.csv` and top-level `*.csv` - experiment summaries, seed results,
  and movement traces.
- `tools/` - plotting/regeneration utilities.

Top-level experiment launch scripts such as `run_5_seeds_mutag_gat_best_tuned.py`
are local execution helpers and are intentionally ignored by Git.

## Setup

```bash
pip install -r CurBench/requirements.txt
pip install -e CurBench
```

## Difficulty Score Generation

The `difficulty_score/` folder contains a utility for computing graph-level
difficulty scores based on structural features.

### Usage

Generate difficulty scores for a dataset:

```bash
python difficulty_score/difficulty.py \
  --dataset PROTEINS \
  --output_csv CurBench/PROTEINS_difficulty.csv \
  --normalization_scope train \
  --fold_idx 0
```

### Supported Datasets

- TU datasets: `MUTAG`, `NCI1`, `PROTEINS`, `DD`, `PTC_MR`
- OGB graphs: `ogbg-molhiv`

### Arguments

- `--dataset`: Dataset name (required)
- `--output_csv`: Output CSV file path (default: `logs/{dataset}_difficulty.csv`)
- `--graphlet4_samples`: Random samples for 4-node graphlet estimation (default: 2000)
- `--seed`: Random seed for sampling (default: 0)
- `--formula`: Difficulty formula to use: `graphlet` or `weighted` (default: `weighted`)
- `--alpha_clustering`: Weight for clustering term (default: 1.0)
- `--beta_diameter`: Weight for diameter term (default: 0.15)
- `--gamma_tag_entropy`: Weight for tag entropy term (default: 0.25)
- `--normalization_scope`: `train` (fit on train split only) or `global` (fit on all graphs, default: `train`)
- `--fold_idx`: For TU datasets with `--normalization_scope train`, the 10-fold cross-validation index [0-9]

### Output CSV Columns

The generated CSV includes:

- `graph_index`: Graph identifier
- `label`: Target label
- `num_nodes`, `num_edges`: Graph size
- `triangles`, `wedges`, `graphlets3`: 3-node graphlet counts
- `estimated_graphlets4_connected`: Estimated 4-node graphlet count
- `total_graphlets_est`: Total graphlet count
- `avg_clustering`: Average clustering coefficient
- `diameter_lcc`: Diameter of largest connected component
- `tag_entropy_norm`: Normalized node attribute entropy
- `difficulty_raw_graphlet`: Log-transformed graphlet count
- `difficulty_raw_weighted`: Weighted difficulty score (graphlet + clustering + diameter + entropy)
- `difficulty_raw`: Raw difficulty (selected by `--formula`)
- `difficulty_0_1`: Min-max normalized difficulty [0, 1]

## Pacing Function

The exact implementation is in:

```text
CurBench/curbench/algorithms/difficulty_curriculum.py
```

For the PROTEINS + GIN pacing comparison, the run used:

```text
dataset = proteins
backbone = gin
seeds = 42, 666, 777, 888, 999
num_epochs = 200
difficulty_csv = CurBench/PROTEINS_difficulty.csv
difficulty_column = tag_entropy_norm
normalize_difficulty = False
curriculum_mode = normal
curriculum_start = 0.20
curriculum_full_epoch = 200
curriculum_power = 2.0
```

At epoch `e`, progress is:

```text
p(e) = clamp(e / E_full, 0, 1)
```

where `E_full = curriculum_full_epoch`, `c0 = curriculum_start`, and
`gamma = curriculum_power`.

The returned competence is clamped to `[c0, 1]`.

### Root Schedule

```text
c(e) = (p(e) * (1 - c0^gamma) + c0^gamma)^(1 / gamma)
```

For `c0 = 0.20`, `E_full = 200`, `gamma = 2.0`:

```text
c(e) = sqrt(0.96 * p(e) + 0.04)
```

### Linear Schedule

```text
c(e) = c0 + (1 - c0) * p(e)
```

For `c0 = 0.20`:

```text
c(e) = 0.20 + 0.80 * p(e)
```

### Step Schedule

The implementation uses four stages:

```text
stage(e) = min(floor(p(e) * 4), 3)
c(e) = c0 + (1 - c0) * stage(e) / 3
```

For `c0 = 0.20`, possible values are:

```text
0.20, 0.4667, 0.7333, 1.00
```

### Exponential Schedule

If `c0 > 0`:

```text
c(e) = c0 * (1 / c0)^p(e)
```

For `c0 = 0.20`:

```text
c(e) = 0.20 * 5^p(e)
```

## Pool Size

After competence is computed:

```text
pool_size(e) = max(batch_size, ceil(c(e) * N_train))
```

where `N_train` is the number of graphs in the training split. The curriculum
selects:

```text
pool_indices(e) = sorted_training_indices[:pool_size(e)]
```

For `curriculum_mode = normal`, difficulty scores are sorted ascending so easier
training graphs enter first.

## Train-Only Normalization and Leakage Prevention

Difficulty normalization is controlled by:

```text
normalize_difficulty
```

The PROTEINS + GIN pacing comparison used `normalize_difficulty = False` because
the selected column was already normalized:

```text
difficulty_column = tag_entropy_norm
```

When `normalize_difficulty = True`, normalization is fit only on the current
training split:

```text
d_i_norm = (d_i - min_train) / (max_train - min_train)
```

where `min_train` and `max_train` are computed only from training graphs. If all
training difficulties are equal, normalized difficulty is set to `0`.

The split-safe path is:

```text
correct:   (d_i - min(train)) / (max(train) - min(train))
incorrect: (d_i - min(all graphs)) / (max(all graphs) - min(all graphs))
```

This prevents split leakage because validation/test graph statistics are not
used during training-time curriculum construction. The difficulty scores
themselves should also be generated in a split-safe way if they use supervised
information.

