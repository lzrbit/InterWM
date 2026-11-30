import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR = os.path.join(BASE_DIR, "output_files")
os.makedirs(OUT_DIR, exist_ok=True)

# =========================
# Nature-like style
# =========================
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42
mpl.rcParams['font.size'] = 18
mpl.rcParams['axes.labelsize'] = 18
mpl.rcParams['axes.linewidth'] = 1.0
mpl.rcParams['xtick.major.width'] = 1.0
mpl.rcParams['ytick.major.width'] = 1.0
mpl.rcParams['xtick.major.size'] = 4
mpl.rcParams['ytick.major.size'] = 4
mpl.rcParams['legend.fontsize'] = 18

# =========================
# Input files
# =========================
file_paths = [
    os.path.join(DATA_DIR, 'style_strong_competition.npy'),
    os.path.join(DATA_DIR, 'style_weak_competition.npy'),
    os.path.join(DATA_DIR, 'style_normal.npy'),
    os.path.join(DATA_DIR, 'style_weak_cooperation.npy'),
    os.path.join(DATA_DIR, 'style_strong_cooperation.npy'),
]

group_labels = [
    'Strong Comp.',
    'Weak Comp.',
    'Normal',
    'Weak Coop.',
    'Strong Coop.',
]
colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3']
markers = ['o', 's', '^', 'D', 'v']
x_pos = np.arange(1, 6)

# =========================
# Load data
# =========================
point_groups = [np.load(fp) for fp in file_paths]

# =========================
# Compute statistics
# col 0 -> distance
# col 1 -> speed
# =========================
distance_mean = []
distance_std = []
speed_mean = []
speed_std = []

for pts in point_groups:
    distance = pts[:, 0]
    speed = pts[:, 1]

    distance_mean.append(np.mean(distance))
    distance_std.append(np.std(distance, ddof=1))   # sample std

    speed_mean.append(np.mean(speed))
    speed_std.append(np.std(speed, ddof=1))         # sample std

distance_mean = np.array(distance_mean)
distance_std = np.array(distance_std)
speed_mean = np.array(speed_mean)
speed_std = np.array(speed_std)

print("Distance mean:", distance_mean)
print("Distance std :", distance_std)
print("Speed mean   :", speed_mean)
print("Speed std    :", speed_std)

# =========================
# Plot
# =========================
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))

# -------- Distance --------
ax = axes[0]
ax.plot(
    x_pos,
    distance_mean,
    linewidth=2.0,
    color='#555555',
    zorder=2
)
for xi, ym, color, mkr in zip(x_pos, distance_mean, colors, markers):
    ax.plot(xi, ym, marker=mkr, markersize=8, color=color, zorder=3)
for xi, ym, ys, color in zip(x_pos, distance_mean, distance_std, colors):
    ax.plot([xi, xi], [ym - ys, ym + ys], color=color, linewidth=1.5, zorder=1)
ax.set_xlabel('')
ax.set_ylabel('Relative distance (m)')
ax.set_xticks(x_pos)
ax.set_xticklabels(group_labels, rotation=30, ha='right')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.xaxis.set_ticks_position('bottom')
ax.yaxis.set_ticks_position('left')

# -------- Speed --------
ax = axes[1]
ax.plot(
    x_pos,
    speed_mean,
    linewidth=2.0,
    color='#555555',
    zorder=2
)
for xi, ym, color, mkr in zip(x_pos, speed_mean, colors, markers):
    ax.plot(xi, ym, marker=mkr, markersize=8, color=color, zorder=3)
for xi, ym, ys, color in zip(x_pos, speed_mean, speed_std, colors):
    ax.plot([xi, xi], [ym - ys, ym + ys], color=color, linewidth=1.5, zorder=1)
ax.set_xlabel('')
ax.set_ylabel('Velocity (m/s)')
ax.set_xticks(x_pos)
ax.set_xticklabels(group_labels, rotation=30, ha='right')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.xaxis.set_ticks_position('bottom')
ax.yaxis.set_ticks_position('left')

fig.tight_layout()

# save
fig.savefig(os.path.join(OUT_DIR, 'fig_3d_style_mean_std.pdf'), dpi=300, bbox_inches='tight')
fig.savefig(os.path.join(OUT_DIR, 'fig_3d_style_mean_std.png'), dpi=300, bbox_inches='tight')

plt.show()