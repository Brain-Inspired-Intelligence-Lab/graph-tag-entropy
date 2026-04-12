import csv
import os

import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def save_history_csv(log_dir, history, file_name='history.csv'):
    keys = ['epoch'] + [k for k in history.keys() if k != 'epoch']
    rows = zip(*[history[k] for k in keys])
    file_path = os.path.join(log_dir, file_name)

    with open(file_path, 'w', newline='') as fp:
        writer = csv.writer(fp)
        writer.writerow(keys)
        for row in rows:
            writer.writerow(row)


def save_curve(log_dir, epochs, curves, title, ylabel, file_name, dpi=100):
    valid_curves = {k: v for k, v in curves.items() if v is not None and len(v) == len(epochs)}
    if len(epochs) == 0 or len(valid_curves) == 0:
        return

    plt.figure(figsize=(8, 5))
    for name, values in valid_curves.items():
        plt.plot(epochs, values, label=name)
    plt.title(title)
    plt.xlabel('Epoch')
    plt.ylabel(ylabel)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(log_dir, file_name), dpi=dpi)
    plt.close()


def save_confusion_matrix(log_dir, labels, predictions, num_classes, file_name, normalize=False, dpi=80, annotate=True):
    if len(labels) == 0 or len(predictions) == 0:
        return

    labels = np.asarray(labels, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)

    mask = (labels >= 0) & (labels < num_classes) & (predictions >= 0) & (predictions < num_classes)
    labels = labels[mask]
    predictions = predictions[mask]
    if len(labels) == 0:
        return

    matrix = np.zeros((num_classes, num_classes), dtype=np.float64)
    np.add.at(matrix, (labels, predictions), 1.0)

    title_suffix = ' (Normalized)' if normalize else ''
    if normalize:
        row_sum = matrix.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0.0] = 1.0
        matrix = matrix / row_sum

    fig_size = max(4, min(8, int(num_classes * 0.6)))
    plt.figure(figsize=(fig_size, fig_size))
    plt.imshow(matrix, interpolation='nearest', cmap='Blues')
    plt.title('Confusion Matrix' + title_suffix)
    plt.colorbar(fraction=0.046, pad=0.04)

    ticks = np.arange(num_classes)
    plt.xticks(ticks, ticks)
    plt.yticks(ticks, ticks)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')

    if annotate:
        threshold = matrix.max() * 0.5 if matrix.size else 0.0
        for i in range(num_classes):
            for j in range(num_classes):
                value = matrix[i, j]
                text = '%.2f' % value if normalize else str(int(value))
                color = 'white' if value > threshold else 'black'
                plt.text(j, i, text, ha='center', va='center', color=color, fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(log_dir, file_name), dpi=dpi)
    plt.close()
