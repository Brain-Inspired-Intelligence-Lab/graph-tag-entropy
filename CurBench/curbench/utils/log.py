import os
import logging
from datetime import datetime


def _default_runs_root():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    workspace_root = os.path.abspath(os.path.join(current_dir, '..', '..', '..', 'runs'))
    return workspace_root


def _sanitize_folder_name(name):
    cleaned = ''.join(ch if (ch.isalnum() or ch in ['-', '_']) else '_' for ch in str(name).strip())
    cleaned = cleaned.strip('_')
    return cleaned if cleaned else 'runs'


def create_log_dir(log_name):
    log_root = os.getenv('CURBENCH_RUNS_DIR', _default_runs_root())
    method_name = log_name.split('-', 1)[0]
    dataset_folder = None
    if method_name == 'difficulty_curriculum':
        method_name = os.getenv('CURBENCH_DIFFICULTY_FOLDER', os.getenv('CURBENCH_DIFFICULTY_COLUMN', method_name))
        dataset_folder = os.getenv('CURBENCH_DATASET_FOLDER')
    method_name = _sanitize_folder_name(method_name)

    method_root = os.path.join(log_root, method_name)
    if dataset_folder:
        method_root = os.path.join(method_root, _sanitize_folder_name(dataset_folder))
    timestamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    run_name = '%s-%s' % (log_name, timestamp)
    log_dir = os.path.join(method_root, run_name)
    os.makedirs(method_root, exist_ok=True)
    if os.path.exists(log_dir):
        idx = 1
        while os.path.exists(log_dir):
            idx += 1
            log_dir = os.path.join(method_root, '%s-%d' % (run_name, idx))
    os.mkdir(log_dir)
    return log_dir


def get_logger(log_file, log_name=None):
    logger = logging.getLogger(log_name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    log_format = logging.Formatter(
        fmt='%(asctime)s\t%(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )

    fh = logging.FileHandler(log_file)
    fh.setFormatter(log_format)
    logger.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setFormatter(log_format)
    logger.addHandler(ch)

    return logger
