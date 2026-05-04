#!/usr/bin/env python3
"""
CurBench experiment runner.

This accepts CLI arguments so wrapper scripts can pass dataset/backbone/seed
values directly instead of relying on a hardcoded configuration.
"""

import argparse
import os
from pathlib import Path

from curbench.algorithms import DifficultyCurriculumTrainer


PROJECT_ROOT = Path(__file__).parent.resolve()


def _default_difficulty_csv(data_name: str) -> str:
    normalized = data_name.replace('-', '_')
    candidates = {
        'proteins': 'PROTEINS_difficulty.csv',
        'nci1': 'NCI1_difficulty.csv',
        'mutag': 'MUTAG_difficulty.csv',
        'molhiv': 'ogbg_molhiv_difficulty.csv',
        'ogbg_molhiv': 'ogbg_molhiv_difficulty.csv',
    }
    filename = candidates.get(normalized, f'{normalized}_difficulty.csv')
    return str(PROJECT_ROOT / filename)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Run a CurBench difficulty-curriculum experiment.')
    parser.add_argument('--dataset', '--data-name', dest='data_name', default='proteins')
    parser.add_argument('--backbone', '--net-name', dest='net_name', default='gin')
    parser.add_argument('--seed', '--random-seed', dest='random_seed', type=int, default=42)
    parser.add_argument('--epochs', '--num-epochs', dest='num_epochs', type=int, default=200)
    parser.add_argument('--gpu-index', dest='gpu_index', type=int, default=0)
    parser.add_argument('--batch-size', dest='batch_size', type=int, default=50)
    parser.add_argument('--lr', dest='lr', type=float, default=None)
    parser.add_argument('--weight-decay', dest='weight_decay', type=float, default=None)
    parser.add_argument('--difficulty-csv', dest='difficulty_csv', default=None)
    parser.add_argument('--difficulty-column', dest='difficulty_column', default='tag_entropy_norm')
    parser.add_argument('--normalize-difficulty', dest='normalize_difficulty', action='store_true')
    parser.add_argument('--curriculum-mode', dest='curriculum_mode', default='normal')
    parser.add_argument('--curriculum-start', dest='curriculum_start', type=float, default=0.2)
    parser.add_argument('--curriculum-full-epoch', dest='curriculum_full_epoch', type=int, default=None)
    parser.add_argument('--curriculum-power', dest='curriculum_power', type=float, default=2.0)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    difficulty_csv = args.difficulty_csv or _default_difficulty_csv(args.data_name)
    curriculum_full_epoch = args.curriculum_full_epoch or args.num_epochs

    if args.lr is not None:
        os.environ['CURBENCH_GRAPH_LR'] = str(args.lr)
    if args.weight_decay is not None:
        os.environ['CURBENCH_WEIGHT_DECAY'] = str(args.weight_decay)
    os.environ['CURBENCH_BATCH_SIZE'] = str(args.batch_size)

    config = {
        'data_name': args.data_name,
        'net_name': args.net_name,
        'gpu_index': args.gpu_index,
        'num_epochs': args.num_epochs,
        'random_seed': args.random_seed,
        'difficulty_csv': difficulty_csv,
        'difficulty_column': args.difficulty_column,
        'normalize_difficulty': args.normalize_difficulty,
        'curriculum_mode': args.curriculum_mode,
        'curriculum_start': args.curriculum_start,
        'curriculum_full_epoch': curriculum_full_epoch,
        'curriculum_power': args.curriculum_power,
    }

    print('Starting training with config:')
    for key, value in config.items():
        print(f'  {key}: {value}')
    print()

    trainer = DifficultyCurriculumTrainer(**config)
    trainer.fit()
    trainer.evaluate()

    print('\n✓ Training and evaluation complete!')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
