#!/usr/bin/env python3
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


DEBUG_PATTERN = re.compile(
    r"\[SPL-DEBUG\]\s+"
    r"epoch=(?P<epoch>\d+)\s+"
    r"rate=(?P<rate>[0-9.]+)\s+"
    r"selected=(?P<selected>\d+)/(?P<total>\d+)\s+"
    r"selected_mean_loss=(?P<selected_mean>[-0-9.eE]+)\s+"
    r"selected_max_loss=(?P<selected_max>[-0-9.eE]+)\s+"
    r"unselected_mean_loss=(?P<unselected_mean>[-0-9.eE]+)\s+"
    r"unselected_min_loss=(?P<unselected_min>[-0-9.eE]+)\s+"
    r"threshold=(?P<threshold>[-0-9.eE]+)"
)


def parse_debug_log(path: Path):
    rows = []
    with path.open('r') as fp:
        for line in fp:
            m = DEBUG_PATTERN.search(line)
            if not m:
                continue
            rows.append({
                'epoch': int(m.group('epoch')),
                'rate': float(m.group('rate')),
                'selected': int(m.group('selected')),
                'total': int(m.group('total')),
                'selected_mean': float(m.group('selected_mean')),
                'selected_max': float(m.group('selected_max')),
                'unselected_mean': float(m.group('unselected_mean')),
                'unselected_min': float(m.group('unselected_min')),
                'threshold': float(m.group('threshold')),
            })
    if not rows:
        raise RuntimeError(f'No SPL-DEBUG lines found in {path}')
    return rows


def save_plot(path: Path, title: str, ylabel: str):
    plt.title(title)
    plt.xlabel('Epoch')
    plt.ylabel(ylabel)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Visualize SPL debug loss-selection evidence.')
    parser.add_argument('--log_file', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    args = parser.parse_args()

    log_file = Path(args.log_file).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = parse_debug_log(log_file)

    epochs = [r['epoch'] for r in rows]
    selected_size = [r['selected'] for r in rows]
    total_size = [r['total'] for r in rows]
    selected_mean = [r['selected_mean'] for r in rows]
    unselected_mean = [r['unselected_mean'] for r in rows]
    selected_max = [r['selected_max'] for r in rows]
    unselected_min = [r['unselected_min'] for r in rows]
    thresholds = [r['threshold'] for r in rows]

    # 1) Data size progression
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, selected_size, label='Selected data size')
    plt.plot(epochs, total_size, label='Total train size', linestyle='--')
    save_plot(
        output_dir / 'spl_debug_selected_size.png',
        'SPL Selected Data Size by Epoch',
        'Number of samples',
    )

    # 2) Mean loss comparison (core easy-vs-hard evidence)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, selected_mean, label='Selected mean loss', marker='o')
    plt.plot(epochs, unselected_mean, label='Unselected mean loss', marker='s')
    plt.yscale('log')  # Log scale to show both small (0.043 vs 0.959) and large (0 vs 81) gaps
    save_plot(
        output_dir / 'spl_debug_mean_loss_comparison.png',
        'SPL Mean Loss: Selected vs Unselected (Log Scale)',
        'Loss (log scale)',
    )

    # 3) Boundary check: selected max vs unselected min
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, selected_max, label='Selected max loss')
    plt.plot(epochs, unselected_min, label='Unselected min loss')
    plt.plot(epochs, thresholds, label='Threshold', linestyle=':')
    save_plot(
        output_dir / 'spl_debug_boundary_check.png',
        'SPL Selection Boundary (Low-Loss First)',
        'Loss',
    )

    # 4) Gap plot
    gap = [u - s for s, u in zip(selected_mean, unselected_mean)]
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, gap, label='Unselected mean - Selected mean')
    plt.axhline(0.0, color='black', linewidth=1, linestyle='--')
    save_plot(
        output_dir / 'spl_debug_loss_gap.png',
        'SPL Easy-Hard Separation Gap',
        'Loss gap',
    )

    # 5) Combined dashboard (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    axes[0, 0].plot(epochs, selected_size, label='Selected data size')
    axes[0, 0].plot(epochs, total_size, label='Total train size', linestyle='--')
    axes[0, 0].set_title('Selected Data Size by Epoch')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Number of samples')
    axes[0, 0].grid(alpha=0.25)
    axes[0, 0].legend()

    axes[0, 1].plot(epochs, selected_mean, label='Selected mean loss', marker='o')
    axes[0, 1].plot(epochs, unselected_mean, label='Unselected mean loss', marker='s')
    axes[0, 1].set_yscale('log')  # Log scale
    axes[0, 1].set_title('Mean Loss Comparison (Log Scale)')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss (log scale)')
    axes[0, 1].grid(alpha=0.25)
    axes[0, 1].legend()

    axes[1, 0].plot(epochs, selected_max, label='Selected max loss')
    axes[1, 0].plot(epochs, unselected_min, label='Unselected min loss')
    axes[1, 0].plot(epochs, thresholds, label='Threshold', linestyle=':')
    axes[1, 0].set_title('Selection Boundary Check')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].grid(alpha=0.25)
    axes[1, 0].legend()

    axes[1, 1].plot(epochs, gap, label='Unselected mean - Selected mean')
    axes[1, 1].axhline(0.0, color='black', linewidth=1, linestyle='--')
    axes[1, 1].set_title('Easy-Hard Separation Gap')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Loss gap')
    axes[1, 1].grid(alpha=0.25)
    axes[1, 1].legend()

    fig.suptitle('SPL Debug Evidence Dashboard', fontsize=14)
    fig.tight_layout(rect=[0, 0.03, 1, 0.97])
    fig.savefig(output_dir / 'spl_debug_dashboard.png', dpi=180)
    plt.close(fig)

    summary = [
        'SPL Debug Visualization Summary',
        '===============================',
        f'Log file: {log_file}',
        f'Epochs parsed: {len(rows)} ({epochs[0]}..{epochs[-1]})',
        f'Selected size: {selected_size[0]} -> {selected_size[-1]} / {total_size[-1]}',
        f'Min mean-loss gap: {min(gap):.6f}',
        f'Max mean-loss gap: {max(gap):.6f}',
        '',
        'Evidence interpretation:',
        '- Positive mean-loss gap indicates selected samples are easier (lower loss) than unselected samples.',
        '- If selected max <= unselected min (or close), selection boundary is consistent with easy-first SPL behavior.',
    ]
    (output_dir / 'spl_debug_viz_summary.txt').write_text('\n'.join(summary) + '\n')

    print('Saved SPL debug visualizations to:', output_dir)
    for p in sorted(output_dir.glob('spl_debug_*')):
        print(' -', p.name)


if __name__ == '__main__':
    main()
