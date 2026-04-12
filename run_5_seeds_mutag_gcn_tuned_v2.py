#!/usr/bin/env python3
"""
Run 5 seeds for MUTAG dataset with tuned GCN hyperparameters (v2: stability-focused).
"""

import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).parent.resolve()
CURBENCH_ROOT = WORKSPACE_ROOT / 'CurBench'
if str(CURBENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(CURBENCH_ROOT))

from curbench.algorithms import DifficultyCurriculumTrainer

PROJECT_ROOT = CURBENCH_ROOT

seeds = [42, 666, 777, 888, 999]

base_config = {
    'data_name': 'mutag',
    'net_name': 'gcn',
    'gpu_index': 0,
    'num_epochs': 150,
    'difficulty_csv': str(PROJECT_ROOT / 'MUTAG_difficulty.csv'),
    'difficulty_column': 'tag_entropy_norm',
    'normalize_difficulty': False,
    'curriculum_mode': 'normal',
    'curriculum_start': 0.3,
    'curriculum_full_epoch': 120,
    'curriculum_power': 1.5,
}

if __name__ == '__main__':
    print("Running MUTAG GCN tuned v2 (stability-focused) for 5 seeds")
    print("=" * 60)

    for i, seed in enumerate(seeds, 1):
        print(f"\n[{i}/5] Running seed {seed}...")
        config = base_config.copy()
        config['random_seed'] = seed

        trainer = DifficultyCurriculumTrainer(**config)
        trainer.fit()
        trainer.evaluate()

        print(f"  ✓ Seed {seed} completed")

    print("\n" + "=" * 60)
    print("✓ All 5 seeds completed!")
