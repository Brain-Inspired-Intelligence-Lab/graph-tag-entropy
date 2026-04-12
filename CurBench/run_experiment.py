#!/usr/bin/env python3
"""
Direct experiment runner—no CLI args needed.
Run from project root with: PYTHONPATH=. /usr/bin/python3 run_experiment.py
"""

from pathlib import Path
from curbench.algorithms import DifficultyCurriculumTrainer

# Get project root
PROJECT_ROOT = Path(__file__).parent.resolve()

# Experiment config (edit these to change parameters)
config = {
    'data_name': 'proteins',
    'net_name': 'gin',
    'gpu_index': 0,
    'num_epochs': 200,
    'random_seed': 42,
    'difficulty_csv': str(PROJECT_ROOT / 'PROTEINS_difficulty.csv'),
    'difficulty_column': 'tag_entropy_norm',
    'normalize_difficulty': False,
    'curriculum_mode': 'normal',
    'curriculum_start': 0.2,
    'curriculum_full_epoch': 200,
    'curriculum_power': 2.0,
}

if __name__ == '__main__':
    print("Starting training with config:")
    for k, v in config.items():
        print(f"  {k}: {v}")
    print()

    trainer = DifficultyCurriculumTrainer(**config)
    trainer.fit()
    trainer.evaluate()

    print("\n✓ Training and evaluation complete!")
