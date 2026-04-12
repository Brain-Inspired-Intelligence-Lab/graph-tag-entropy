#!/usr/bin/env python3
from pathlib import Path
import os
from curbench.algorithms import DifficultyCurriculumTrainer

PROJECT_ROOT = Path(__file__).parent.resolve()

seeds = [42, 666, 777, 888, 999]

base_config = {
    'data_name': 'mutag',
    'net_name': 'gin',
    'gpu_index': 0,
    'num_epochs': 200,
    'difficulty_csv': str(PROJECT_ROOT / 'CurBench' / 'MUTAG_difficulty.csv'),
    'difficulty_column': 'tag_entropy_norm',
    'normalize_difficulty': False,
    'curriculum_mode': 'normal',
    'curriculum_start': 0.25,
    'curriculum_full_epoch': 140,
    'curriculum_power': 1.5,
}

def set_env():
    os.environ['CURBENCH_BATCH_SIZE'] = '16'
    os.environ['CURBENCH_GRAPH_LR'] = '0.0006'
    os.environ['CURBENCH_WEIGHT_DECAY'] = '0.001'
    os.environ['CURBENCH_LR_SCHEDULER'] = 'cosine'
    os.environ['CURBENCH_COSINE_ETA_MIN'] = '1e-5'

if __name__ == '__main__':
    set_env()
    print('Running MUTAG+GIN best-try config for 5 seeds')
    print('=' * 60)

    for i, seed in enumerate(seeds, 1):
        print(f'\n[{i}/5] Running seed {seed}...')
        config = base_config.copy()
        config['random_seed'] = seed

        trainer = DifficultyCurriculumTrainer(**config)
        trainer.fit()
        trainer.evaluate()

        print(f'  ✓ Seed {seed} completed')

    print('\n' + '=' * 60)
    print('✓ All 5 seeds completed!')
