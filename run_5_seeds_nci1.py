#!/usr/bin/env python3
import sys
from pathlib import Path

# Setup path
WORKSPACE_ROOT = Path(__file__).parent.resolve()
CURBENCH_ROOT = WORKSPACE_ROOT / 'CurBench'
if str(CURBENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(CURBENCH_ROOT))

from curbench.algorithms import DifficultyCurriculumTrainer

# NCI1 configuration with default hyperparameters
seeds = [42, 666, 777, 888, 999]
data_name = "nci1"
net_name = "gcn"
num_epochs = 200

# Find difficulty CSV
PROJECT_ROOT = CURBENCH_ROOT
difficulty_csv = PROJECT_ROOT / 'NCI1_difficulty.csv'

if __name__ == '__main__':
    print(f"\n{'='*60}")
    print(f"Running NCI1 with GCN - Default Hyperparameters")
    print(f"{'='*60}\n")

    for seed in seeds:
        print(f"\n{'='*60}")
        print(f"Running seed {seed}...")
        print(f"{'='*60}\n")

        trainer = DifficultyCurriculumTrainer(
            data_name=data_name,
            net_name=net_name,
            gpu_index=0,
            num_epochs=num_epochs,
            random_seed=seed,
            difficulty_csv=str(difficulty_csv),
            difficulty_column='tag_entropy_norm',
            normalize_difficulty=False,
            curriculum_mode='normal',
            curriculum_start=0.2,
            curriculum_full_epoch=num_epochs,
            curriculum_power=2.0,
        )

        trainer.fit()
        trainer.evaluate()
        print(f"\nCompleted seed {seed}\n")

    print(f"\n{'='*60}")
    print(f"All NCI1 GCN runs completed!")
    print(f"{'='*60}\n")
