import csv
from collections import defaultdict
from pathlib import Path
import statistics as stats
import matplotlib.pyplot as plt

# Paths (adjust if needed)
csv_path = Path(r"D:/curbench/runs_curriculum/separate/proteins_gin_pacing_methods_4x5/20260419_124510/movement_trace.csv")
out_path = Path(r"D:/curbench/runs_curriculum/separate/proteins_gin_pacing_methods_4x5/20260419_124510/movement_plot.png")

by_cfg_seed = defaultdict(lambda: defaultdict(dict))
with csv_path.open('r', newline='') as f:
    reader = csv.DictReader(f)
    for row in reader:
        cfg = row['config']
        seed = str(row['seed'])
        epoch = int(row['epoch'])
        frac = float(row['pool_fraction'])
        by_cfg_seed[cfg][seed][epoch] = frac

color_map = {
    'root': 'tab:blue',
    'linear': 'tab:orange',
    'step': 'tab:green',
    'exponential': 'tab:red',
}

fig, ax = plt.subplots(figsize=(11,6), dpi=160)
ax.tick_params(axis='both', labelsize=15)

handles = []
labels = []
for cfg_name, seeds_map in by_cfg_seed.items():
    all_epochs = sorted({ep for seed_map in seeds_map.values() for ep in seed_map.keys()})
    mean_y = []
    std_y = []
    for ep in all_epochs:
        vals = [seed_map[ep] for seed_map in seeds_map.values() if ep in seed_map]
        mean_y.append(sum(vals) / len(vals))
        std_y.append(stats.pstdev(vals) if len(vals) > 1 else 0.0)

    line = ax.plot(all_epochs, mean_y, linewidth=3.8, color=color_map.get(cfg_name, None), alpha=0.95)[0]
    lower = [max(0.0, m - s) for m, s in zip(mean_y, std_y)]
    upper = [min(1.0, m + s) for m, s in zip(mean_y, std_y)]
    ax.fill_between(all_epochs, lower, upper, alpha=0.18, color=line.get_color())

    handles.append(line)
    labels.append(cfg_name)

# Remove title and legend text as requested
# ax.set_title('')
ax.set_xlabel('Epoch', fontsize=18)
ax.set_ylabel('Training pool fraction seen', fontsize=18)
ax.set_ylim(0.0, 1.02)
ax.grid(True, alpha=0.25)

# Add visible legend for the line color explanation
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
