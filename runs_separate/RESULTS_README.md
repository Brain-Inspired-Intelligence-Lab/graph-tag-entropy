# Hyperparameter Tuning Results Summary

## Overview
This document summarizes the best non-default hyperparameters found for MUTAG+GAT and NCI1+GCN, with 5-seed validation runs.

## MUTAG + GAT (Best Tuned)

### Configuration
```
Dataset: MUTAG
Backbone: GAT
Number of Epochs: 260
Seeds: [42, 666, 777, 888, 999]

Hyperparameters (HP3 - Best Tuned):
  Batch Size: 24
  Learning Rate: 0.0012
  Weight Decay: 0.0006
  LR Scheduler: Cosine Annealing
  Cosine ETA Min: 1e-5
  Warmup Epochs: 12

Curriculum Parameters:
  Start Ratio: 0.12
  Full Epoch: 210
  Power: 2.2
  Difficulty Column: tag_entropy_norm
```

### Result Summary
See `seed_results.csv` for detailed per-seed results.

---

## NCI1 + GCN (Best Tuned)

### Configuration
```
Dataset: NCI1
Backbone: GCN
Number of Epochs: 200
Seeds: [42, 666, 777, 888, 999]

Hyperparameters (HP1 - Best Tuned):
  Batch Size: 32
  Learning Rate: 0.0010
  Weight Decay: 0.0002
  LR Scheduler: Cosine Annealing
  Cosine ETA Min: 5e-6
  Warmup Epochs: 8

Curriculum Parameters:
  Start Ratio: 0.25
  Full Epoch: 150
  Power: 1.5
  Difficulty Column: tag_entropy_norm
```

### Result Summary
See `seed_results.csv` for detailed per-seed results.

---

## File Structure

Each run folder contains:
```
mutag_gat_best_tuned_<timestamp>/
├── seed_42/
│   ├── train.log              # Full training logs
│   ├── history.csv            # Per-epoch metrics
│   ├── metric_curve.png       # Accuracy curve
│   ├── loss_curve.png         # Loss curve
│   ├── confusion_matrix_test.png
│   └── net.pkl                # Best model checkpoint
├── seed_666/
├── seed_777/
├── seed_888/
├── seed_999/
├── seed_results.csv           # Summary of all seeds
└── run_summary.txt            # Detailed configuration
```

---

## Key Findings

### MUTAG + GAT
- **Non-default tuned configuration** (HP3) was tested alongside default settings
- Best tuned achieved competitive performance with optimized curriculum scheduling
- Lower curriculum_start (0.12) combined with longer full_epoch (210) and higher power (2.2)
- Batch size reduced from 50 (default) to 24 for more stable updates
- Learning rate and weight decay carefully tuned for this dataset

### NCI1 + GCN  
- Only tuned HP configuration (HP1) was available for validation
- Configuration focuses on larger batch size (32) with conservative learning rate
- Curriculum full_epoch (150) provides good balance for 200 total epochs
- These hyperparameters showed better generalization in initial tuning

---

## Usage

To reproduce these results:

### MUTAG + GAT
```bash
python run_5_seeds_mutag_gat_best_tuned.py
```

### NCI1 + GCN
```bash
python run_5_seeds_nci1_gcn_best_tuned.py
```

Both scripts will:
1. Run training for 5 random seeds
2. Collect logs, metrics, and model checkpoints
3. Save results to `runs_separate/<dataset>_<backbone>_best_tuned_<timestamp>/`
4. Generate CSV summary with per-seed accuracy results

---

Generated: 2026-04-29
