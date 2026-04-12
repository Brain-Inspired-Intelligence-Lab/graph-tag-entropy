import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from curbench.algorithms import DifficultyCurriculumTrainer


parser = argparse.ArgumentParser()
parser.add_argument('--data', type=str, default='proteins')
parser.add_argument('--net', type=str, default='gin')
parser.add_argument('--gpu', type=int, default=0)
parser.add_argument('--epochs', type=int, default=200)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--difficulty_csv', type=str, default='')
parser.add_argument('--difficulty_column', type=str, default='tag_entropy_norm')
parser.add_argument('--normalize_difficulty', action='store_true')
parser.add_argument('--curriculum_mode', type=str, default='normal', choices=['normal', 'anti'])
parser.add_argument('--curriculum_start', type=float, default=0.2)
parser.add_argument('--curriculum_full_epoch', type=int, default=200)
parser.add_argument('--curriculum_power', type=float, default=2.0)
args = parser.parse_args()


if __name__ == '__main__':
    if args.difficulty_csv:
        difficulty_csv = Path(args.difficulty_csv)
        if not difficulty_csv.is_absolute() and not difficulty_csv.exists():
            project_relative = PROJECT_ROOT / difficulty_csv
            if project_relative.exists():
                difficulty_csv = project_relative
    else:
        dataset_folder = args.data.split('-')[0].upper()
        difficulty_csv = PROJECT_ROOT / f'{dataset_folder}_difficulty.csv'

    trainer = DifficultyCurriculumTrainer(
        data_name=args.data,
        net_name=args.net,
        gpu_index=args.gpu,
        num_epochs=args.epochs,
        random_seed=args.seed,
        difficulty_csv=str(difficulty_csv),
        difficulty_column=args.difficulty_column,
        normalize_difficulty=args.normalize_difficulty,
        curriculum_mode=args.curriculum_mode,
        curriculum_start=args.curriculum_start,
        curriculum_full_epoch=args.curriculum_full_epoch,
        curriculum_power=args.curriculum_power,
    )
    trainer.fit()
    trainer.evaluate()
