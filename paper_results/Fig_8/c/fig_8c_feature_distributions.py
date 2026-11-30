import os
import glob
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR = os.path.join(BASE_DIR, "output_files")

fontsize = 18
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial"],
})

COL_FIRST = "#042753"  # AV goes first
COL_YIELD = "#6F0303"  # AV yields


def load_concat_feature(group_dir, feature_index):
    """Concatenate one feature column across every scenario file in a group dir."""
    feats = []
    for fp in sorted(glob.glob(os.path.join(group_dir, "*.npy"))):
        data = np.load(fp)
        if np.isnan(data).any():
            print(f"NaN detected in {os.path.basename(fp)}, skipping.")
            continue
        feats.append(data[:, feature_index])
    if len(feats) == 0:
        raise ValueError(f"No valid data loaded from {group_dir}.")
    return np.concatenate(feats, axis=0)


# feature column index -> x-axis label
feature_indices = [0, 1, 2]
xlabels = {
    0: "AV speed (m/s)",
    1: "BV speed (m/s)",
    2: "Inter-vehicle distance (m)",
}
n_bins = 50
xlims = {0: None, 1: None, 2: (3.5, 15)}
ylims = {0: (0, 0.3), 1: (0, 0.15), 2: (0, 0.06)}

first_dir = os.path.join(DATA_DIR, "av_goes_first")
yield_dir = os.path.join(DATA_DIR, "av_yields")

# 1 row x 3 columns
fig, axes = plt.subplots(1, 3, figsize=(13, 3.5), sharey=False)

for ax, fi in zip(axes, feature_indices):
    f1 = load_concat_feature(first_dir, fi)
    f2 = load_concat_feature(yield_dir, fi)

    w1 = np.ones_like(f1, dtype=float) / len(f1)
    w2 = np.ones_like(f2, dtype=float) / len(f2)

    if xlims[fi] is not None:
        x_min, x_max = xlims[fi]
    else:
        all_f = np.concatenate([f1, f2], axis=0)
        x_min, x_max = np.percentile(all_f, [1, 99])
        pad = 0.03 * (x_max - x_min + 1e-12)
        x_min, x_max = x_min - pad, x_max + pad

    bin_edges = np.linspace(x_min, x_max, n_bins + 1)

    ax.hist(f1, bins=bin_edges, weights=w1, color=COL_FIRST, histtype="bar",
            edgecolor=COL_FIRST, linewidth=0.6, alpha=0.85)
    ax.hist(f2, bins=bin_edges, weights=w2, color=COL_YIELD, histtype="bar",
            edgecolor=COL_YIELD, linewidth=0.6, alpha=0.70)

    ax.set_xlabel(xlabels.get(fi, f"Feature {fi}"), fontsize=fontsize)
    ax.tick_params(labelsize=fontsize)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False, axis="x")
    ax.set_xlim((x_min, x_max) if xlims[fi] is None else xlims[fi])
    ax.set_ylim(ylims[fi] if ylims[fi] is not None else (0, None))

axes[0].set_ylabel("Frequency", fontsize=fontsize)

# shared top legend
handles = [
    mpatches.Patch(facecolor=COL_FIRST, edgecolor=COL_FIRST, label="AV goes first"),
    mpatches.Patch(facecolor=COL_YIELD, edgecolor=COL_YIELD, label="AV yields"),
]
fig.legend(
    handles=handles,
    loc="upper center",
    ncol=2,
    frameon=False,
    bbox_to_anchor=(0.5, 1.08),
    prop={"size": fontsize},
    handlelength=1.2,
    handletextpad=0.6,
    columnspacing=1.2,
)

fig.tight_layout(rect=[0, 0, 1, 0.95])

os.makedirs(OUT_DIR, exist_ok=True)
plt.savefig(os.path.join(OUT_DIR, "fig_8c_feature_distributions.pdf"), format="pdf", dpi=300, bbox_inches="tight")
