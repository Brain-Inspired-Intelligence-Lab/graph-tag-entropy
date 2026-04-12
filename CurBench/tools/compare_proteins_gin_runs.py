#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd

PATTERNS = [
    'base-proteins-gin-200-42-*',
    'spl-proteins-gin-200-42-*',
    'difficulty_curriculum-proteins-gin-200-42-*',
]


def extract_metric(text: str, key: str) -> float | None:
    match = re.search(rf"{re.escape(key)}\s*=\s*([0-9]*\.?[0-9]+)", text)
    if not match:
        return None
    return float(match.group(1))


def collect_runs(search_roots: List[Path]) -> pd.DataFrame:
    rows: List[Dict] = []
    seen = set()

    for root in search_roots:
        if not root.exists():
            continue
        for pattern in PATTERNS:
            for run_dir in sorted(root.glob(pattern)):
                if not run_dir.is_dir():
                    continue
                run_name = run_dir.name
                if run_name in seen:
                    continue
                seen.add(run_name)

                log_file = run_dir / 'train.log'
                if not log_file.exists():
                    continue

                text = log_file.read_text(errors='ignore')
                best_valid = None
                final_test = None

                best_candidates = re.findall(r"Best Valid Acc\s*=\s*([0-9]*\.?[0-9]+)", text)
                if best_candidates:
                    best_valid = float(best_candidates[-1])

                test_candidates = re.findall(r"Final Test Acc\s*=\s*([0-9]*\.?[0-9]+)", text)
                if test_candidates:
                    final_test = float(test_candidates[-1])

                algorithm = run_name.split('-')[0]
                status = 'complete' if final_test is not None else 'incomplete'
                rows.append(
                    {
                        'run_name': run_name,
                        'algorithm': algorithm,
                        'best_valid_acc': best_valid,
                        'final_test_acc': final_test,
                        'status': status,
                        'run_dir': str(run_dir),
                    }
                )

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(['algorithm', 'run_name']).reset_index(drop=True)
    return df


def make_plot(df: pd.DataFrame, output_png: Path) -> None:
    complete = df[df['status'] == 'complete'].copy()
    if complete.empty:
        return

    agg = complete.groupby('algorithm', as_index=False).agg(
        mean_test=('final_test_acc', 'mean'),
        max_test=('final_test_acc', 'max'),
        count=('final_test_acc', 'count'),
    )

    x = range(len(agg))
    width = 0.36

    plt.figure(figsize=(8, 5))
    plt.bar([i - width / 2 for i in x], agg['mean_test'], width=width, label='Mean Test Acc')
    plt.bar([i + width / 2 for i in x], agg['max_test'], width=width, label='Best Test Acc')
    plt.xticks(list(x), agg['algorithm'])
    plt.ylim(0.0, 1.0)
    plt.ylabel('Accuracy')
    plt.title('PROTEINS + GIN (200 epochs, seed 42)')
    plt.grid(axis='y', alpha=0.25)
    plt.legend()

    for i, row in agg.iterrows():
        plt.text(i - width / 2, row['mean_test'] + 0.01, f"{row['mean_test']:.4f}", ha='center', fontsize=8)
        plt.text(i + width / 2, row['max_test'] + 0.01, f"{row['max_test']:.4f}", ha='center', fontsize=8)

    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_png, dpi=180)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--roots',
        nargs='*',
        default=[
            '/mnt/46A4D2B5A4D2A729/curbench/runs',
            '/mnt/46A4D2B5A4D2A729/curbench/CurBench/runs',
        ],
    )
    parser.add_argument(
        '--output_dir',
        default='/mnt/46A4D2B5A4D2A729/curbench/CurBench/runs/evidence/proteins_gin_comparison',
    )
    args = parser.parse_args()

    roots = [Path(p) for p in args.roots]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = collect_runs(roots)
    csv_path = output_dir / 'comparison.csv'
    df.to_csv(csv_path, index=False)

    plot_path = output_dir / 'comparison_plot.png'
    make_plot(df, plot_path)

    latest = None
    target = 'difficulty_curriculum-proteins-gin-200-42-20260330-212741'
    if not df.empty:
        latest_rows = df[df['run_name'] == target]
        if not latest_rows.empty:
            latest = latest_rows.iloc[0]

    summary_path = output_dir / 'summary.txt'
    with summary_path.open('w') as f:
        f.write(f'Total matched runs: {len(df)}\n')
        if latest is not None:
            f.write(f"Latest run: {latest['run_name']}\n")
            f.write(f"Latest best valid: {latest['best_valid_acc']}\n")
            f.write(f"Latest final test: {latest['final_test_acc']}\n")

            complete_dc = df[(df['algorithm'] == 'difficulty_curriculum') & (df['status'] == 'complete')]
            if not complete_dc.empty:
                prev = complete_dc[complete_dc['run_name'] != target]
                if not prev.empty:
                    prev_mean = prev['final_test_acc'].mean()
                    delta = float(latest['final_test_acc']) - float(prev_mean)
                    f.write(f"Previous DC mean final test: {prev_mean:.4f}\n")
                    f.write(f"Delta vs previous DC mean: {delta:+.4f}\n")

    print('Saved artifacts:')
    print(f' - {csv_path}')
    print(f' - {plot_path}')
    print(f' - {summary_path}')


if __name__ == '__main__':
    main()
