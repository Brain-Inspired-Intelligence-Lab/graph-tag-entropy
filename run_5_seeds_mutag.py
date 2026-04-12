#!/usr/bin/env python3
"""
Run 5 seeds for MUTAG dataset with tag entropy difficulty.
"""

import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).parent.resolve()
CURBENCH_ROOT = WORKSPACE_ROOT / 'CurBench'
if str(CURBENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(CURBENCH_ROOT))

from curbench.algorithms import DifficultyCurriculumTrainer

PROJECT_ROOT = CURBENCH_ROOT

# Seeds to run
seeds = [42, 666, 777, 888, 999]

# Base config
base_config = {
    'data_name': 'mutag',
    'net_name': 'gcn',
    'gpu_index': 0,
    'num_epochs': 200,
    'difficulty_csv': str(PROJECT_ROOT / 'MUTAG_difficulty.csv'),
    'difficulty_column': 'tag_entropy_norm',
    'normalize_difficulty': False,
    'curriculum_mode': 'normal',
    'curriculum_start': 0.2,
    'curriculum_full_epoch': 200,
    'curriculum_power': 2.0,
}

if __name__ == '__main__':
    print("Running MUTAG with tag_entropy difficulty for 5 seeds")
    print("=" * 60)

    for i, seed in enumerate(seeds, 1):
        print(f"\n[{i}/5] Running seed {seed}...")
        config = base_config.copy()
        config['random_seed'] = seed

        print(f"  Config: seed={seed}, dataset=mutag, net=gcn, difficulty=tag_entropy_norm")

        trainer = DifficultyCurriculumTrainer(**config)
        trainer.fit()
        trainer.evaluate()

        print(f"  ✓ Seed {seed} completed")

    print("\n" + "=" * 60)
    print("✓ All 5 seeds completed!")
