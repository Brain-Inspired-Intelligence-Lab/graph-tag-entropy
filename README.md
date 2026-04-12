# CurBench Workspace

This repository is a unified workspace for CurBench graph curriculum learning experiments.
It contains the core CurBench codebase, experiment scripts, dataset utilities, and run logs/scripts used for MUTAG, NCI1, and PROTEINS studies.

## What is included

- `CurBench/` - the main CurBench framework and documentation
- top-level `run_*.py` scripts - experiment entry points and sweeps
- `mutag_gin_sweep_results.csv` - sweep results summary
- `.gitignore` - excludes generated outputs, caches, virtual environments, and large artifacts

## Setup

```bash
pip install -r CurBench/requirements.txt
pip install -e CurBench
```

## Common usage

```bash
python CurBench/run.py
python CurBench/run_5_seeds.py
python run_5_seeds.py
```

## Notes

- Large generated files such as datasets, logs, checkpoints, and run directories are intentionally ignored.
- If you need a specific experiment entry point, check the top-level `run_*.py` scripts or the `CurBench/examples/` directory.

## Original project

The main CurBench project documentation remains in [CurBench/README.md](CurBench/README.md).
