import os
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR = os.path.join(BASE_DIR, "output_files")

plt.rcParams['font.family'] = 'Arial'
FONTSIZE = 19

# driving styles (one bar per style), shared across all five metric panels
labels = ['Strong Cooperation', 'Weak Cooperation', 'Normal', 'Weak Competition', 'Strong Competition']
colors = ['#2ca02c', '#98df8a', '#aec7e8', '#ff9896', '#d62728']

# (data stem in data/, y-axis label)
metrics = [
    ('collision_rate', 'Collision Rate (%)'),
    ('red_light_violation', 'Red Light Violation (%)'),
    ('off_road', 'Off Road (%)'),
    ('longitudinal_acceleration', 'Long. Accel. (m/s²)'),
    ('lateral_acceleration', 'Lat. Accel. (m/s²)'),
]

fig, axes = plt.subplots(1, 5, figsize=(15, 4))
x = np.arange(len(labels))

for ax, (stem, ylabel) in zip(axes, metrics):
    arr = np.load(os.path.join(DATA_DIR, stem + '.npy'))  # shape (2, 5): [mean, std]
    means, stds = arr[0], arr[1]
    ax.bar(x, means, yerr=stds, capsize=2, color=colors, edgecolor='black', linewidth=0.6, width=0.5)
    ax.set_ylabel(ylabel, fontsize=FONTSIZE)
    ax.set_xticks([])
    ax.tick_params(axis='y', labelsize=FONTSIZE)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

# shared legend on top
handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor='black', linewidth=0.6) for c in colors]
fig.legend(handles, labels, loc='upper center', ncol=3, fontsize=FONTSIZE,
           frameon=False, bbox_to_anchor=(0.5, 1.0))

fig.subplots_adjust(top=0.72, bottom=0.05, left=0.07, right=0.98, wspace=0.45)

os.makedirs(OUT_DIR, exist_ok=True)
fig.savefig(os.path.join(OUT_DIR, 'fig_6_style_metrics_bars.pdf'), bbox_inches='tight')
