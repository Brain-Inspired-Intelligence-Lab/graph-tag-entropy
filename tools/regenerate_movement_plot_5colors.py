import csv
from collections import defaultdict
from pathlib import Path
import statistics as stats
import matplotlib.pyplot as plt

# Target run folder
run_dir = Path(r"D:/curbench/runs_curriculum/proteins_gin_movement_5x5/20260417_221205")
csv_path = run_dir / 'movement_trace.csv'
out_path = run_dir / 'movement_plot_5colors.png'

by_cfg_seed = defaultdict(lambda: defaultdict(dict))
with csv_path.open('r', newline='') as f:
    reader = csv.DictReader(f)
    for row in reader:
        cfg = row['config']
        seed = str(row['seed'])
        epoch = int(row['epoch'])
        frac = float(row['pool_fraction'])
        by_cfg_seed[cfg][seed][epoch] = frac

fig, ax = plt.subplots(figsize=(11,6), dpi=160)
ax.tick_params(axis='both', labelsize=15)

# Use distinct colors (5-color palette)
palette = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
handles = []
labels = []

for i, (cfg_name, seeds_map) in enumerate(sorted(by_cfg_seed.items())):
    color = palette[i % len(palette)]
    all_epochs = sorted({ep for seed_map in seeds_map.values() for ep in seed_map.keys()})
    mean_y = []
    std_y = []
    for ep in all_epochs:
        vals = [seed_map[ep] for seed_map in seeds_map.values() if ep in seed_map]
        mean_y.append(sum(vals) / len(vals))
        std_y.append(stats.pstdev(vals) if len(vals) > 1 else 0.0)

    line = ax.plot(all_epochs, mean_y, linewidth=3.8, color=color, alpha=0.95)[0]
    lower = [max(0.0, m - s) for m, s in zip(mean_y, std_y)]
    upper = [min(1.0, m + s) for m, s in zip(mean_y, std_y)]
    ax.fill_between(all_epochs, lower, upper, alpha=0.18, color=line.get_color())

    handles.append(line)
    labels.append(cfg_name)

ax.set_xlabel('Epoch', fontsize=18)
ax.set_ylabel('Training pool fraction seen', fontsize=18)
ax.set_ylim(0.0, 1.02)
ax.grid(True, alpha=0.25)

# Visible legend
legend = ax.legend(handles, labels, loc='lower right', fontsize=17, frameon=True)
legend.get_frame().set_alpha(0.95)
legend.get_frame().set_edgecolor('#333333')
try:
    legend.set_title('Schedule', prop={'size': 15})
except Exception:
    pass

fig.tight_layout()
fig.savefig(out_path, dpi=200)
print('Saved:', out_path)
plt.close(fig)
