#!/usr/bin/env python3
import argparse
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


TRAIN_DATA_PATTERN = re.compile(r"\[(\s*\d+)\]\s+Train Data\s*=\s*(\d+)")


def read_history_csv(history_path: Path):
    epochs = []
    train_loss = []
    valid_loss = []
    train_metric = []
    valid_metric = []

    with history_path.open('r', newline='') as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            epochs.append(int(row['epoch']))
            train_loss.append(float(row['train_loss']))
            valid_loss.append(float(row['valid_loss']))
            train_metric.append(float(row['train_metric']))
            valid_metric.append(float(row['valid_metric']))

    return {
        'epoch': epochs,
        'train_loss': train_loss,
        'valid_loss': valid_loss,
        'train_metric': train_metric,
        'valid_metric': valid_metric,
    }


def read_train_data_curve(train_log_path: Path):
    epoch_to_train_data = {}
    with train_log_path.open('r') as fp:
        for line in fp:
            match = TRAIN_DATA_PATTERN.search(line)
            if not match:
                continue
            epoch = int(match.group(1))
            train_data = int(match.group(2))
            epoch_to_train_data[epoch] = train_data

    epochs = sorted(epoch_to_train_data.keys())
    values = [epoch_to_train_data[e] for e in epochs]
    return epochs, values


def plot_two_lines(epochs_a, values_a, label_a, epochs_b, values_b, label_b, title, ylabel, output_file: Path):
    plt.figure(figsize=(8, 5))
    plt.plot(epochs_a, values_a, label=label_a)
    plt.plot(epochs_b, values_b, label=label_b)
    plt.title(title)
    plt.xlabel('Epoch')
    plt.ylabel(ylabel)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_file, dpi=180)
    plt.close()


def write_summary_txt(output_file: Path, base_hist, spl_hist, base_train_data_last, spl_train_data_start, spl_train_data_last):
    base_best_valid = max(base_hist['valid_metric'])
    spl_best_valid = max(spl_hist['valid_metric'])

    lines = [
        'SPL Curriculum Evidence Summary',
        '===============================',
        f"Base best valid acc: {base_best_valid:.4f}",
        f"SPL best valid acc:  {spl_best_valid:.4f}",
        '',
        f"Base train data (fixed): {base_train_data_last}",
        f"SPL train data (start): {spl_train_data_start}",
        f"SPL train data (end):   {spl_train_data_last}",
        '',
        'Interpretation:',
        '- If SPL train data increases over epochs while Base stays constant, curriculum scheduling is active.',
    ]
    output_file.write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description='Create evidence plots comparing SPL vs Base runs.')
    parser.add_argument('--base_run_dir', type=str, required=True)
    parser.add_argument('--spl_run_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    args = parser.parse_args()

    base_run_dir = Path(args.base_run_dir).resolve()
    spl_run_dir = Path(args.spl_run_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    base_history = read_history_csv(base_run_dir / 'history.csv')
    spl_history = read_history_csv(spl_run_dir / 'history.csv')

    base_td_epochs, base_td_values = read_train_data_curve(base_run_dir / 'train.log')
    spl_td_epochs, spl_td_values = read_train_data_curve(spl_run_dir / 'train.log')

    plot_two_lines(
        base_td_epochs, base_td_values, 'Base',
        spl_td_epochs, spl_td_values, 'SPL',
        'Train Data per Epoch (Curriculum Evidence)',
        'Train Data Size',
        output_dir / 'train_data_size_comparison.png'
    )

    plot_two_lines(
        base_history['epoch'], base_history['valid_metric'], 'Base',
        spl_history['epoch'], spl_history['valid_metric'], 'SPL',
        'Validation Accuracy per Epoch',
        'Valid Accuracy',
        output_dir / 'valid_accuracy_comparison.png'
    )

    plot_two_lines(
        base_history['epoch'], base_history['train_loss'], 'Base train loss',
        spl_history['epoch'], spl_history['train_loss'], 'SPL train loss',
        'Train Loss per Epoch',
        'Train Loss',
        output_dir / 'train_loss_comparison.png'
    )

    plot_two_lines(
        base_history['epoch'], base_history['valid_loss'], 'Base valid loss',
        spl_history['epoch'], spl_history['valid_loss'], 'SPL valid loss',
        'Validation Loss per Epoch',
        'Valid Loss',
        output_dir / 'valid_loss_comparison.png'
    )

    write_summary_txt(
        output_dir / 'summary.txt',
        base_history,
        spl_history,
        base_td_values[-1],
        spl_td_values[0],
        spl_td_values[-1],
    )

    print('Saved evidence visualizations to:', output_dir)
    for p in sorted(output_dir.glob('*')):
        print(' -', p.name)


if __name__ == '__main__':
    main()
