#!/usr/bin/env python3
"""
Run 5 seeds for NCI1 dataset with GAT backbone.
"""

from pathlib import Path
from curbench.algorithms import DifficultyCurriculumTrainer

PROJECT_ROOT = Path(__file__).parent.resolve() / 'CurBench'

seeds = [42, 666, 777, 888, 999]

base_config = {
    'data_name': 'nci1',
    'net_name': 'gat',
    'gpu_index': 0,
    'num_epochs': 200,
    'difficulty_csv': str(PROJECT_ROOT / 'NCI1_difficulty.csv'),
    'difficulty_column': 'tag_entropy_norm',
    'normalize_difficulty': False,
    'curriculum_mode': 'normal',
    'curriculum_start': 0.2,
    'curriculum_full_epoch': 200,
    'curriculum_power': 2.0,
}

if __name__ == '__main__':
    print("Running NCI1 with GAT backbone for 5 seeds")
    print("=" * 60)

    for i, seed in enumerate(seeds, 1):
        print(f"\n[{i}/5] Running seed {seed}...")
        config = base_config.copy()
        config['random_seed'] = seed

        print(f"  Config: seed={seed}, dataset=nci1, backbone=gat, difficulty=tag_entropy_norm")

        trainer = DifficultyCurriculumTrainer(**config)
        trainer.fit()
        trainer.evaluate()

        print(f"  ✓ Seed {seed} completed")

    print("\n" + "=" * 60)
    print("✓ All 5 seeds completed!")
