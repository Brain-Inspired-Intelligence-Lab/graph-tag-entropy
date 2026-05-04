import os
import matplotlib.pyplot as plt
import numpy as np

# Data extracted from Table I (image) across backbones and datasets
data = {
    'Baseline': [
        # GCN
        73.68, 70.71, 69.59,
        # GAT
        69.47, 64.46, 56.74,
        # GIN
        86.84, 74.11, 79.32,
    ],
    'Standard CL': [
        # GCN
        74.74, 73.21, 71.39,
        # GAT
        72.63, 69.82, 59.37,
        # GIN
        88.42, 77.14, 82.04,
    ],
    'Ours (Default)': [
        # GCN
        72.63, 71.43, 71.49,
        # GAT
        73.68, 66.43, 59.51,
        # GIN
        84.21, 77.86, 78.44,
    ],
    'Ours (Tuned)': [
        # GCN (NCI1 missing for tuned in table)
        74.73, 71.96,
        # GAT
        72.32, 61.36,
        # GIN
        85.26, 75.53, 81.61,
    ],
}

categories = [
    'GCN / MUTAG', 'GCN / PROTEINS', 'GCN / NCI1',
    'GAT / MUTAG', 'GAT / PROTEINS', 'GAT / NCI1',
    'GIN / MUTAG', 'GIN / PROTEINS', 'GIN / NCI1',
]

methods = {
    'Baseline': data['Baseline'],
    'Standard CL': data['Standard CL'],
    'Ours (Default)': data['Ours (Default)'],
    'Ours (Tuned)': [
        74.73, 71.96, np.nan,
        70.52, 72.32, 61.36,
        85.26, 75.53, 81.61,
    ],
}

colors = {
    'Standard CL': "#4e8ab6",
    'Baseline': "#ce925d",
    'Ours (Default)': "#6dbc6d",
    'Ours (Tuned)': "#b95151",
}

out_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'runs_separate')
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, 'accuracy_bar_plot.png')

# --- Remove the plt.style.use() block entirely ---

fig, ax = plt.subplots(figsize=(12,6))

# Set facecolor to white and add the light grey grid from your reference image
ax.set_facecolor('white')
ax.grid(True, color='#e6e6e6', linestyle='-', linewidth=0.5)
ax.set_axisbelow(True) # Ensures grid stays behind the bars

# Plot grouped bars
x = np.arange(len(categories))
n_methods = len(methods)
width = 0.18
offsets = (np.arange(n_methods) - (n_methods - 1) / 2) * width

for i, (label, vals) in enumerate(methods.items()):
    vals_arr = np.array(vals, dtype=float)
    ax.bar(x + offsets[i], vals_arr, width=width, label=label, color=colors.get(label))

ax.set_xticks(x)
ax.set_xticklabels(categories, rotation=30, ha='right')
ax.set_ylim(50, 100)
ax.set_yticks(range(50, 101, 5))
ax.set_xlabel('Backbone / Dataset')
ax.set_ylabel('Accuracy (%)')
ax.set_title('Accuracy by Backbone, Dataset, and Method')
ax.legend(ncol=2)

plt.tight_layout()
plt.savefig(out_path, dpi=200)
print(f'Saved bar plot to {out_path}')

# --- GAT-only plot -------------------------------------------------
# Create a focused grouped bar chart for GAT across four datasets
gat_datasets = ['MUTAG', 'PROTEINS', 'NCI1', 'ogbg-molhiv']
gat_methods = {
    'Baseline': [69.47, 64.46, 56.74, 68.07],
    'Standard CL': [72.63, 69.82, 59.37, 72.64],
    'Ours (Default)': [73.68, 66.43, 59.51, 69.10],
    'Ours (Tuned)': [70.52, 72.32, 61.36, 70.52],
}

fig2, ax2 = plt.subplots(figsize=(8,5))

# Apply the same white background and light grid to the second plot
ax2.set_facecolor('white')
ax2.grid(True, color='#e6e6e6', linestyle='-', linewidth=0.5)
ax2.set_axisbelow(True)

x = np.arange(len(gat_datasets))
n_methods = len(gat_methods)
width = 0.18
offsets = (np.arange(n_methods) - (n_methods - 1) / 2) * width

for i, (label, vals) in enumerate(gat_methods.items()):
    vals_arr = np.array(vals, dtype=float)
    ax2.bar(x + offsets[i], vals_arr, width=width, label=label, color=colors.get(label))

ax2.set_xticks(x)
ax2.set_xticklabels(gat_datasets)
ax2.set_ylim(50, 85)
ax2.set_yticks(range(50, 86, 5))
ax2.set_xlabel('Dataset')
ax2.set_ylabel('Accuracy (%)')
ax2.legend(ncol=2)

plt.tight_layout()
out_path_gat = os.path.join(out_dir, 'accuracy_gat_plot.png')
fig2.savefig(out_path_gat, dpi=200)
print(f'Saved GAT bar plot to {out_path_gat}')
