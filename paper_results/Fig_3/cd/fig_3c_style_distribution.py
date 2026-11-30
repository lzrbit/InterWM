import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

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
    'Strong\nCompetition',
    'Weak\nCompetition',
    'Normal',
    'Weak\nCooperation',
    'Strong\nCooperation',
]

# Nature-ish palette
colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3']

markers = ['o', 's', '^', 'D', 'v']


def compute_kde_grid(points, xlim=None, ylim=None, gridsize=250, bw_method=None, pad_ratio=0.08):
    """
    Compute a 2D KDE grid.

    Args:
        points: ndarray, shape (N, 2)
        xlim, ylim: tuple or None
        gridsize: int
        bw_method: KDE bandwidth, e.g. 'scott', 'silverman' or a float
        pad_ratio: automatic padding ratio around the data

    Returns:
        xx, yy, zz
    """
    points = np.asarray(points)
    x = points[:, 0]
    y = points[:, 1]

    if xlim is None:
        xpad = (x.max() - x.min()) * pad_ratio if x.max() > x.min() else 1.0
        xlim = (x.min() - xpad, x.max() + xpad)
    if ylim is None:
        ypad = (y.max() - y.min()) * pad_ratio if y.max() > y.min() else 1.0
        ylim = (y.min() - ypad, y.max() + ypad)

    xx, yy = np.meshgrid(
        np.linspace(xlim[0], xlim[1], gridsize),
        np.linspace(ylim[0], ylim[1], gridsize)
    )

    kde = gaussian_kde(np.vstack([x, y]), bw_method=bw_method)
    zz = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)

    return xx, yy, zz


def density_level_from_mass(zz, mass=0.85):
    """
    Compute the contour threshold corresponding to a cumulative probability mass.
    A larger mass yields an outer (looser) boundary.

    Args:
        zz: 2D density array
        mass: float in (0,1), e.g. 0.8, 0.85, 0.9

    Returns:
        level: float
    """
    z = zz.ravel()
    z_sorted = np.sort(z)[::-1]
    cumsum = np.cumsum(z_sorted)
    cumsum = cumsum / cumsum[-1]

    idx = np.searchsorted(cumsum, mass)
    idx = min(idx, len(z_sorted) - 1)
    return z_sorted[idx]


# =========================
# Load data
# =========================
point_groups = [np.load(fp) for fp in file_paths]

for i, pts in enumerate(point_groups):
    print(f'{group_labels[i]}: shape = {pts.shape}')

# =========================
# Global axis range
# =========================
all_points = np.vstack(point_groups)
x_all = all_points[:, 0]
y_all = all_points[:, 1]

xpad = (x_all.max() - x_all.min()) * 0.08 if x_all.max() > x_all.min() else 1.0
ypad = (y_all.max() - y_all.min()) * 0.08 if y_all.max() > y_all.min() else 1.0

xlim = (x_all.min() - xpad, x_all.max() + xpad)
ylim = (y_all.min() - ypad, y_all.max() + ypad)

# =========================
# Plot
# =========================
fig, ax = plt.subplots(figsize=(7.2, 5))

for pts, label, color, marker in zip(point_groups, group_labels, colors, markers):
    # scatter
    ax.scatter(
        pts[:, 0],
        pts[:, 1],
        s=18,
        color=color,
        marker=marker,
        alpha=0.55,
        edgecolors='none',
        label=label,
        zorder=2
    )

    # KDE
    xx, yy, zz = compute_kde_grid(
        pts,
        xlim=xlim,
        ylim=ylim,
        gridsize=250,
        bw_method='scott'   # can also be a float, e.g. 0.25, 0.35
    )

    # pick an outer contour level
    level = density_level_from_mass(zz, mass=0.75)

    # filled region (very light)
    ax.contourf(
        xx, yy, zz,
        levels=[level, zz.max()],
        colors=[color],
        alpha=0.08,
        zorder=1
    )

    # boundary line
    ax.contour(
        xx, yy, zz,
        levels=[level],
        colors=[color],
        linewidths=2.0,
        zorder=3
    )

# =========================
# Axis styling
# =========================
ax.set_xlabel('Relative distance (m)')
ax.set_ylabel('Velocity (m/s)')
ax.set_xlim(xlim)
ax.set_ylim(ylim)

# remove top/right spines
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# ticks only on left/bottom
ax.xaxis.set_ticks_position('bottom')
ax.yaxis.set_ticks_position('left')

ax.legend(
    frameon=False,
    loc='center left',
    bbox_to_anchor=(1.0, 0.5),
    ncol=1,
    columnspacing=0.5,
    handletextpad=0.2,
    markerscale=1.8,   # enlarge the markers in the legend
)


# layout
fig.tight_layout()
fig.subplots_adjust(top=0.82)

# save
fig.savefig(os.path.join(OUT_DIR, 'fig_3c_style_distribution.pdf'), dpi=300, bbox_inches='tight')
fig.savefig(os.path.join(OUT_DIR, 'fig_3c_style_distribution.png'), dpi=300, bbox_inches='tight')

plt.show()