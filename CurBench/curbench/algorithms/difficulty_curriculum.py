import csv
import math
import os
import torch
from torch.utils.data import Subset

from .base import BaseTrainer, BaseCL


class DifficultyCurriculum(BaseCL):
    def __init__(self, difficulty_csv, difficulty_column,
                 normalize_difficulty, curriculum_mode,
                 curriculum_start, curriculum_full_epoch, curriculum_power,
                 curriculum_schedule='root'):
        super(DifficultyCurriculum, self).__init__()

        self.name = 'difficulty_curriculum'
        self.epoch = 0

        self.difficulty_csv = difficulty_csv
        self.difficulty_column = difficulty_column
        self.normalize_difficulty = normalize_difficulty
        self.curriculum_mode = curriculum_mode
        self.curriculum_start = curriculum_start
        self.curriculum_full_epoch = curriculum_full_epoch
        self.curriculum_power = curriculum_power
        self.curriculum_schedule = curriculum_schedule

        self.trace_csv = os.environ.get('CURBENCH_CURRICULUM_TRACE_CSV', '')
        self.trace_config = os.environ.get('CURBENCH_TRACE_CONFIG', '')
        self.trace_seed = os.environ.get('CURBENCH_TRACE_SEED', '')


    def data_prepare(self, loader, **kwargs):
        super().data_prepare(loader)

        difficulty_by_index = self._load_difficulty_map(
            self.difficulty_csv,
            self.difficulty_column,
        )

        difficulties = []
        missing = []
        for local_index in range(self.data_size):
            data = self.dataset.dataset[local_index]
            graph_index = int(getattr(data, 'graph_index', local_index))
            if graph_index not in difficulty_by_index:
                missing.append(graph_index)
                continue
            difficulties.append((local_index, difficulty_by_index[graph_index]))

        if len(missing) > 0:
            preview = sorted(set(missing))[:10]
            raise ValueError(
                'Difficulty CSV does not cover all training graphs. '
                + 'Missing graph_index examples: ' + str(preview)
            )

        if self.normalize_difficulty and len(difficulties) > 0:
            values = [score for _, score in difficulties]
            min_v = min(values)
            max_v = max(values)
            denom = max_v - min_v
            if denom == 0:
                difficulties = [(idx, 0.0) for idx, _ in difficulties]
            else:
                difficulties = [
                    (idx, (score - min_v) / denom)
                    for idx, score in difficulties
                ]

        reverse = self.curriculum_mode == 'anti'
        difficulties.sort(key=lambda x: x[1], reverse=reverse)
        self.sorted_indices = [idx for idx, _ in difficulties]


    def data_curriculum(self, **kwargs):
        self.epoch += 1

        competence = self._competence(self.epoch)
        pool_size = max(self.batch_size, int(math.ceil(competence * self.data_size)))
        pool_indices = self.sorted_indices[:pool_size]
        self._trace_curriculum(competence, pool_size)
        curriculum_dataset = Subset(self.dataset, pool_indices)
        return self._dataloader(curriculum_dataset, shuffle=True)


    def loss_curriculum(self, outputs, labels, indices, **kwargs):
        return torch.mean(self.criterion(outputs, labels))


    def _load_difficulty_map(self, difficulty_csv, difficulty_column):
        if difficulty_csv == '':
            raise ValueError('difficulty_csv is required for DifficultyCurriculum')
        if not os.path.exists(difficulty_csv):
            raise FileNotFoundError('difficulty CSV not found: %s' % difficulty_csv)

        raw_scores = []
        with open(difficulty_csv, newline='') as f:
            reader = csv.DictReader(f)
            if difficulty_column not in reader.fieldnames:
                raise ValueError(
                    "Column '%s' not found in difficulty CSV. Available columns: %s"
                    % (difficulty_column, reader.fieldnames)
                )
            for row in reader:
                graph_index = int(row['graph_index'])
                score = float(row[difficulty_column])
                raw_scores.append((graph_index, score))

        difficulty_by_index = {}
        for graph_index, score in raw_scores:
            difficulty_by_index[graph_index] = score

        return difficulty_by_index


    def _competence(self, epoch):
        if self.curriculum_full_epoch <= 0:
            return 1.0

        progress = min(max(epoch / float(self.curriculum_full_epoch), 0.0), 1.0)

        if self.curriculum_schedule == 'linear':
            competence = self.curriculum_start + (1.0 - self.curriculum_start) * progress
        elif self.curriculum_schedule == 'step':
            stages = 4
            stage = min(int(progress * stages), stages - 1)
            competence = self.curriculum_start + (1.0 - self.curriculum_start) * (stage / float(stages - 1))
        elif self.curriculum_schedule == 'exponential':
            if self.curriculum_start <= 0.0:
                competence = progress
            else:
                competence = self.curriculum_start * ((1.0 / self.curriculum_start) ** progress)
        else:
            start_term = self.curriculum_start ** self.curriculum_power
            competence = (progress * (1.0 - start_term) + start_term) ** (1.0 / self.curriculum_power)

        return min(max(competence, self.curriculum_start), 1.0)


    def _trace_curriculum(self, competence, pool_size):
        if self.trace_csv == '':
            return

        write_header = not os.path.exists(self.trace_csv)
        with open(self.trace_csv, 'a', newline='') as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    'config',
                    'seed',
                    'epoch',
                    'competence',
                    'pool_size',
                    'data_size',
                    'pool_fraction',
                    'curriculum_start',
                    'curriculum_full_epoch',
                    'curriculum_power',
                    'curriculum_schedule',
                    'curriculum_mode',
                ],
            )
            if write_header:
                writer.writeheader()
            writer.writerow(
                {
                    'config': self.trace_config,
                    'seed': self.trace_seed,
                    'epoch': self.epoch,
                    'competence': float(competence),
                    'pool_size': int(pool_size),
                    'data_size': int(self.data_size),
                    'pool_fraction': float(pool_size) / float(self.data_size),
                    'curriculum_start': self.curriculum_start,
                    'curriculum_full_epoch': self.curriculum_full_epoch,
                    'curriculum_power': self.curriculum_power,
                    'curriculum_schedule': self.curriculum_schedule,
                    'curriculum_mode': self.curriculum_mode,
                }
            )


class DifficultyCurriculumTrainer(BaseTrainer):
    def __init__(self, data_name, net_name, gpu_index, num_epochs, random_seed,
                 difficulty_csv, difficulty_column,
                 normalize_difficulty, curriculum_mode,
                 curriculum_start, curriculum_full_epoch, curriculum_power,
                 curriculum_schedule='root'):

        difficulty_folder = difficulty_column
        if difficulty_folder.endswith('_norm'):
            difficulty_folder = difficulty_folder[:-5]
        os.environ['CURBENCH_DIFFICULTY_COLUMN'] = difficulty_column
        os.environ['CURBENCH_DIFFICULTY_FOLDER'] = difficulty_folder
        os.environ['CURBENCH_DATASET_FOLDER'] = data_name.split('-')[0]

        cl = DifficultyCurriculum(
            difficulty_csv=difficulty_csv,
            difficulty_column=difficulty_column,
            normalize_difficulty=normalize_difficulty,
            curriculum_mode=curriculum_mode,
            curriculum_start=curriculum_start,
            curriculum_full_epoch=curriculum_full_epoch,
            curriculum_power=curriculum_power,
            curriculum_schedule=curriculum_schedule,
        )

        super(DifficultyCurriculumTrainer, self).__init__(
            data_name, net_name, gpu_index, num_epochs, random_seed, cl)
