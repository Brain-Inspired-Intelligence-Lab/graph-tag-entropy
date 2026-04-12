#!/usr/bin/env python3
from __future__ import annotations

import csv
import os
from pathlib import Path

from curbench.algorithms import DifficultyCurriculumTrainer

PROJECT_ROOT = Path(__file__).parent.resolve()

SEEDS = [666, 888]

CONFIGS = [
    {
        "name": "cfg_default",
        "num_epochs": 200,
        "curriculum_start": 0.2,
        "curriculum_full_epoch": 200,
        "curriculum_power": 2.0,
        "env": {
            "CURBENCH_BATCH_SIZE": "50",
            "CURBENCH_GRAPH_LR": "0.001",
            "CURBENCH_WEIGHT_DECAY": "0.0",
            "CURBENCH_LR_SCHEDULER": "constant",
        },
    },
    {
        "name": "cfg_cosine_mild",
        "num_epochs": 200,
        "curriculum_start": 0.2,
        "curriculum_full_epoch": 150,
        "curriculum_power": 1.5,
        "env": {
            "CURBENCH_BATCH_SIZE": "32",
            "CURBENCH_GRAPH_LR": "0.0008",
            "CURBENCH_WEIGHT_DECAY": "0.0005",
            "CURBENCH_LR_SCHEDULER": "cosine",
            "CURBENCH_COSINE_ETA_MIN": "1e-5",
        },
    },
    {
        "name": "cfg_cosine_strongreg",
        "num_epochs": 200,
        "curriculum_start": 0.25,
        "curriculum_full_epoch": 140,
        "curriculum_power": 1.5,
        "env": {
            "CURBENCH_BATCH_SIZE": "16",
            "CURBENCH_GRAPH_LR": "0.0006",
            "CURBENCH_WEIGHT_DECAY": "0.001",
            "CURBENCH_LR_SCHEDULER": "cosine",
            "CURBENCH_COSINE_ETA_MIN": "1e-5",
        },
    },
    {
        "name": "cfg_constant_smallbatch",
        "num_epochs": 200,
        "curriculum_start": 0.2,
        "curriculum_full_epoch": 180,
        "curriculum_power": 2.0,
        "env": {
            "CURBENCH_BATCH_SIZE": "16",
            "CURBENCH_GRAPH_LR": "0.0008",
            "CURBENCH_WEIGHT_DECAY": "0.0005",
            "CURBENCH_LR_SCHEDULER": "constant",
        },
    },
]


def apply_env(env_updates: dict[str, str]) -> dict[str, str | None]:
    tracked = [
        "CURBENCH_BATCH_SIZE",
        "CURBENCH_GRAPH_LR",
        "CURBENCH_WEIGHT_DECAY",
        "CURBENCH_LR_SCHEDULER",
        "CURBENCH_COSINE_ETA_MIN",
        "CURBENCH_WARMUP_EPOCHS",
    ]
    old = {key: os.environ.get(key) for key in tracked}
    for key in tracked:
        if key in env_updates:
            os.environ[key] = env_updates[key]
        elif key in os.environ:
            del os.environ[key]
    return old


def restore_env(old: dict[str, str | None]) -> None:
    for key, value in old.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def run_one(seed: int, cfg: dict) -> float:
    config = {
        "data_name": "mutag",
        "net_name": "gin",
        "gpu_index": 0,
        "num_epochs": cfg["num_epochs"],
        "random_seed": seed,
        "difficulty_csv": str(PROJECT_ROOT / "CurBench" / "MUTAG_difficulty.csv"),
        "difficulty_column": "tag_entropy_norm",
        "normalize_difficulty": False,
        "curriculum_mode": "normal",
        "curriculum_start": cfg["curriculum_start"],
        "curriculum_full_epoch": cfg["curriculum_full_epoch"],
        "curriculum_power": cfg["curriculum_power"],
    }

    trainer = DifficultyCurriculumTrainer(**config)
    trainer.fit()
    return trainer.evaluate()


if __name__ == "__main__":
    results = []

    print("Running MUTAG+GIN focused hyperparameter sweep")
    print("=" * 80)
    for cfg in CONFIGS:
        print(f"\nConfig: {cfg['name']}")
        print(f"  epochs={cfg['num_epochs']} curriculum_start={cfg['curriculum_start']} curriculum_full_epoch={cfg['curriculum_full_epoch']} curriculum_power={cfg['curriculum_power']}")
        print(f"  env={cfg['env']}")

        old_env = apply_env(cfg["env"])
        try:
            for seed in SEEDS:
                print(f"  -> seed={seed}")
                final_acc = run_one(seed, cfg)
                print(f"     final_test_acc={final_acc:.4f}")
                results.append(
                    {
                        "config": cfg["name"],
                        "seed": seed,
                        "final_test_acc": f"{final_acc:.4f}",
                        "num_epochs": cfg["num_epochs"],
                        "curriculum_start": cfg["curriculum_start"],
                        "curriculum_full_epoch": cfg["curriculum_full_epoch"],
                        "curriculum_power": cfg["curriculum_power"],
                        "batch_size": cfg["env"].get("CURBENCH_BATCH_SIZE", ""),
                        "lr": cfg["env"].get("CURBENCH_GRAPH_LR", ""),
                        "weight_decay": cfg["env"].get("CURBENCH_WEIGHT_DECAY", ""),
                        "scheduler": cfg["env"].get("CURBENCH_LR_SCHEDULER", ""),
                        "cosine_eta_min": cfg["env"].get("CURBENCH_COSINE_ETA_MIN", ""),
                    }
                )
        finally:
            restore_env(old_env)

    out_csv = PROJECT_ROOT / "mutag_gin_sweep_results.csv"
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 80)
    print(f"Saved results to {out_csv}")
