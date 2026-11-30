"""Shared renderer for the Fig.3f interaction-comparison bar charts.

For each interaction stage (before / during / after) the influence of every
transfer type is summarised by the mean (bar height) and standard deviation
(error bar) of its learned sub-matrix, loaded from ``../e/data``.
"""
import os
import numpy as np
import matplotlib.pyplot as plt

FIGSIZE = (5, 6)
BASE_FONTSIZE = 20
LABEL_FONTSIZE = 20
TICK_FONTSIZE = 20
LEGEND_FONTSIZE = 18

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "font.size": BASE_FONTSIZE,
})

# Muted palette; the first ``num_bars`` colours are used.
PALETTE = ["#4477AA", "#EE6677", "#228833", "#CCBB44"]


def plot_interaction_comparison(prefixes, block_suffixes, legend_labels,
                                stage_labels, ylabel, data_dir, save_path):
    """Grouped bar chart of per-transfer-type influence across interaction stages.

    Args:
        prefixes: npy filename prefixes, one per stage (e.g. ``bv_first_before``).
        block_suffixes: semantic block names shared across stages
            (e.g. ``sv_to_real_bv_state``); one bar per suffix.
        legend_labels: legend text, aligned with ``block_suffixes``.
        stage_labels: x tick labels, aligned with ``prefixes``.
        ylabel: y-axis label.
        data_dir: directory holding the ``{prefix}_{suffix}.npy`` files.
        save_path: output figure path.
    """
    num_bars = len(block_suffixes)

    means, variances = [], []
    for prefix in prefixes:
        for suffix in block_suffixes:
            arr = np.load(os.path.join(data_dir, f"{prefix}_{suffix}.npy"))
            means.append(float(np.mean(arr)))
            variances.append(float(np.var(arr)))

    # x positions: one tight cluster of bars per stage, larger gap between stages
    within_gap = 0.0
    between_gap = 0.55
    bar_width = 0.16
    step = bar_width + within_gap

    x_positions = []
    start = 0.0
    for _ in prefixes:
        for i in range(num_bars):
            x_positions.append(start + i * step)
        start = x_positions[-1] + bar_width + between_gap
    x = np.array(x_positions)

    bar_colors = (PALETTE[:num_bars]) * len(prefixes)

    fig, ax = plt.subplots(figsize=FIGSIZE)
    for i, (xi, yi) in enumerate(zip(x, means)):
        ax.bar(
            xi, yi,
            width=bar_width,
            color=bar_colors[i],
            alpha=0.7,
            label=legend_labels[i % num_bars],
        )

    stds = np.sqrt(np.array(variances))
    ax.errorbar(x, means, yerr=stds, fmt="none", ecolor="black", elinewidth=0.9, capsize=2)

    group_centers = [np.mean(x[i * num_bars:(i + 1) * num_bars]) for i in range(len(prefixes))]
    ax.set_xticks(group_centers)
    ax.set_xticklabels(stage_labels, fontsize=TICK_FONTSIZE)
    ax.set_ylabel(ylabel, fontsize=LABEL_FONTSIZE)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0, 1)

    # one legend entry per transfer type
    handles, labels = ax.get_legend_handles_labels()
    seen, uniq_h, uniq_l = set(), [], []
    for h, l in zip(handles, labels):
        if l not in seen:
            seen.add(l)
            uniq_h.append(h)
            uniq_l.append(l)
    ax.legend(uniq_h, uniq_l, frameon=False, loc="upper left", ncol=1, fontsize=LEGEND_FONTSIZE)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
