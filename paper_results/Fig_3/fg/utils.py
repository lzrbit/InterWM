import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams['font.family'] = 'Arial'

# Shared style labels (single source of truth for all plots)
STYLE_LABELS = ['Style 1', 'Style 2', 'Style 3', 'Style 4', 'Style 5']


def plot_grouped_style_bar(
    mean_list,
    std_list,
    group_labels,
    style_labels=None,
    xlabel='Transfer Type',
    ylabel='Value',
    figsize=(10, 6),
    fontsize=14,
    save_path=None,
    group_width=0.6,
    alpha=0.9,
    capsize=4,
):
    """Grouped bar chart with error bars: one group per transfer type, one bar
    per driving style.
    """
    num_groups = len(mean_list)
    num_styles = len(mean_list[0])

    style_labels = [f'Style {i+1}' for i in range(num_styles)]
    colors = [None] * num_styles
    hatches = [None] * num_styles

    means = np.array(mean_list)
    stds = np.array(std_list)

    x = np.arange(num_groups)
    bar_width = group_width / num_styles

    fig, ax = plt.subplots(figsize=figsize)

    for i in range(num_styles):
        offset = (i - (num_styles - 1) / 2) * bar_width + bar_width / 2
        ax.bar(
            x + offset,
            means[:, i],
            width=bar_width,
            yerr=stds[:, i],
            capsize=capsize,
            label=style_labels[i],
            color=colors[i],
            hatch=hatches[i],
            alpha=alpha,
            align='center'
        )

    ax.set_xticks(x)
    ax.set_xticklabels(group_labels, rotation=15, fontsize=fontsize)
    ax.tick_params(axis='y', labelsize=fontsize)
    ax.set_ylabel(ylabel, fontsize=fontsize)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()

    fig.savefig(save_path, dpi=300)
