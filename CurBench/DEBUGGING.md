# CurBench Debugging Guide (Linux + VS Code)

This guide is for debugging training runs like:

```bash
cd /mnt/46A4D2B5A4D2A729/curbench/CurBench
PYTHONPATH=. /usr/bin/python3 examples/difficulty_curriculum.py \
  --data proteins --net gin --seed 42 --epochs 200 --gpu 0 \
  --difficulty_csv /mnt/46A4D2B5A4D2A729/curbench/CurBench/PROTEINS_difficulty.csv
```

## 1) Fast sanity checks before deep debugging

Run these first to catch most setup issues quickly:

```bash
cd /mnt/46A4D2B5A4D2A729/curbench/CurBench
PYTHONPATH=. /usr/bin/python3 -m pip install -e .
PYTHONPATH=. /usr/bin/python3 examples/difficulty_curriculum.py --data proteins --net gin --epochs 3 --seed 42 --gpu 0 --difficulty_csv PROTEINS_difficulty.csv
```

What to confirm:
- Command starts and prints train/valid lines per epoch.
- A new folder is created under `runs/`.
- `train.log` appears inside that run folder.

## 2) Debug in VS Code with breakpoints (recommended)

### A. Put breakpoints in high-value locations

Start with these files and methods:
- `curbench/algorithms/difficulty_curriculum.py`
  - `DifficultyCurriculum.data_prepare`
  - `DifficultyCurriculum._load_difficulty_map`
  - `DifficultyCurriculum.data_curriculum`
  - `DifficultyCurriculum._competence`
- `curbench/trainers/graph_classifier.py`
  - `GraphClassifier._init_dataloader`
  - `GraphClassifier._train`
  - `GraphClassifier._evaluate_loader`
- `curbench/datasets/graph/tudataset.py`
  - `get_tudataset_dataset` (split + graph_index assignment)

### B. Run debugger

- Open `examples/difficulty_curriculum.py`.
- Press `F5` (or Run and Debug).
- Use these arguments:

```text
--data proteins --net gin --seed 42 --epochs 20 --gpu 0 --difficulty_csv PROTEINS_difficulty.csv
```

Tips:
- Use `--epochs 20` while debugging to keep cycles short.
- In watch panel, inspect `self.sorted_indices`, `pool_size`, `competence`, `best_metric`.

## 3) Terminal-based debugging with pdb

If you prefer terminal-only debugging:

```bash
cd /mnt/46A4D2B5A4D2A729/curbench/CurBench
PYTHONPATH=. /usr/bin/python3 -m pdb examples/difficulty_curriculum.py --data proteins --net gin --epochs 20 --seed 42 --gpu 0 --difficulty_csv PROTEINS_difficulty.csv
```

Useful pdb commands:
- `b curbench/algorithms/difficulty_curriculum.py:25` (set breakpoint)
- `c` (continue)
- `n` (next line)
- `s` (step into)
- `p variable_name` (print)
- `pp variable_name` (pretty print)
- `w` (show stack)

## 4) What to verify for difficulty curriculum logic

### A. Difficulty CSV integrity

The CSV must have:
- `graph_index` column
- difficulty column used by `--difficulty_column` (default is `difficulty_0_1`)

Failures here raise clear errors from `_load_difficulty_map`:
- file not found
- missing difficulty column
- missing graph indices for train split

### B. Curriculum growth

Inside `data_curriculum`, verify:
- `competence` increases from `curriculum_start` toward `1.0`
- `pool_size` grows over epochs
- `pool_indices` comes from sorted easy→hard (or reversed in anti mode)

### C. Train/valid behavior

In `GraphClassifier._train`, verify:
- `loss.backward()` is called each iteration
- `best_metric` updates and saves `net.pkl`
- validation runs every epoch (`log_interval = 1`)

## 5) Common warnings/errors and what they mean

### Warning: pin_memory with no accelerator

You may see:

```text
'pin_memory' argument is set as true but no accelerator is found
```

This is usually harmless on CPU runs. Training still works.

### CUDA selected but not available

If `--gpu 0` is set and CUDA is unavailable, code falls back to CPU in model init.

### Slow debug loops

Use these for faster iteration:
- lower epochs (e.g., 3–20)
- keep `proteins` + `gin` baseline
- avoid full sweeps while debugging logic

## 6) Read outputs after each run

Each run creates a directory under `runs/` named like:

```text
difficulty_curriculum-proteins-gin-200-42-YYYYMMDD-HHMMSS
```

Key files:
- `train.log`: epoch-by-epoch logs + final metrics
- `net.pkl`: best model by validation metric
- `history.csv`: train/valid metric history

## 7) Minimal debug checklist

- Command and args are correct.
- CSV path is correct and has required columns.
- Breakpoint hits in `data_prepare` and `_train`.
- `pool_size` increases over time.
- `Best Valid Acc` updates and `net.pkl` exists.
- Final `evaluate()` prints valid/test metrics.

---

If you want, I can also add a ready-to-run `.vscode/launch.json` so you can press `F5` without retyping arguments.
