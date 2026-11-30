"""Shared renderer for the Fig.3e interpretability matrices.

The interpretability matrix is a 3x4 block grid. Six blocks are fixed structural
masks (defined here); the other six are learned and are passed in (loaded from
``data/`` by the per-panel scripts).
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import ListedColormap, PowerNorm

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Fixed structural blocks of the 3x4 grid (identical across all panels).
STRUCT_1_1 = np.array([[1, 0, 1, 0],
                       [0, 1, 0, 0],
                       [0, 0, 1, 0],
                       [0, 0, 0, 1]], dtype=float)
STRUCT_1_2 = np.zeros((4, 4), dtype=float)
STRUCT_1_3 = np.zeros((4, 4), dtype=float)
STRUCT_2_2 = np.array([[1, 0, 1, 0],
                       [0, 1, 0, 0],
                       [0, 0, 1, 0],
                       [0, 0, 0, 1]], dtype=float)
STRUCT_3_3 = np.array([[1, 0, 1, 0],
                       [0, 1, 0, 1],
                       [0, 0, 1, 0],
                       [0, 0, 0, 1]], dtype=float)
STRUCT_1_4 = np.array([[0, 0],
                       [0, 0],
                       [1, 0],
                       [0, 1]], dtype=float)


def plot_interpretability_matrix(block_2_1, block_2_3, block_3_1, block_3_2,
                                 block_2_4, block_3_4, save_path):
    """Render the 3x4 interpretability grid and save it to ``save_path``.

    The six arguments are the learned sub-matrices, placed at their grid
    positions (row, col): (2,1), (2,3), (3,1), (3,2), (2,4), (3,4).
    """
    blocks = [
        [STRUCT_1_1, STRUCT_1_2, STRUCT_1_3, STRUCT_1_4],
        [block_2_1, STRUCT_2_2, block_2_3, block_2_4],
        [block_3_1, block_3_2, STRUCT_3_3, block_3_4],
    ]

    # Colormap + nonlinear norm
    base = plt.get_cmap("Reds")(np.linspace(0, 1, 256))
    cmap = ListedColormap(base)
    norm = PowerNorm(gamma=0.5, vmin=0.0, vmax=1.0)

    # Axes with a bigger gap between col3 and col4 (GridSpec with a spacer column)
    nrows, ncols = len(blocks), len(blocks[0])  # 3, 4

    fig = plt.figure(figsize=(9, 8))
    gs = fig.add_gridspec(
        nrows, 5,
        width_ratios=[1, 1, 1, 0.01, 0.65],  # spacer column controls the extra gap
        wspace=0.1,
        hspace=0.1
    )

    axes = np.empty((nrows, ncols), dtype=object)
    for i in range(nrows):
        for j in range(ncols):
            gs_col = j if j < 3 else 4  # map j=3 to GridSpec col=4 (col=3 is the spacer)
            axes[i, j] = fig.add_subplot(gs[i, gs_col])

    # Borders + labels
    green_border_color = "#2ca02c"
    red_border_color = "#d62728"
    border_lw = 3.0

    # green border: whole first row + diagonal blocks (1,1),(2,2)
    highlight = {(0, 0), (0, 1), (0, 2), (0, 3), (1, 1), (2, 2)}
    label_fs = 24

    col_labels_top = [
        ["lon. dis.", "lat. dis.", "lon. vel.", "heading"],
        ["lon. dis.", "lat. dis.", "lon. vel.", "lat. vel."],
        ["lon. dis.", "lat. dis.", "lon. vel.", "lat. vel."],
        ["acc.", "yaw rat."],
    ]
    row_labels_left = [
        ["lon. dis.", "lat. dis.", "lon. vel.", "heading"],
        ["lon. dis.", "lat. dis.", "lon. vel.", "lat. vel."],
        ["lon. dis.", "lat. dis.", "lon. vel.", "lat. vel."],
    ]
    col_group_colors = ["#f90101", "#fb04ef", "#b700ff", "#f90101"]
    row_group_colors = ["#f90101", "#fb04ef", "#b700ff"]

    assert len(col_labels_top) == ncols
    for j in range(ncols):
        assert len(col_labels_top[j]) == blocks[0][j].shape[1]
    assert len(row_labels_left) == nrows and all(len(x) == blocks[0][0].shape[0] for x in row_labels_left)

    top_y = 1.02
    left_x = -0.02

    # Draw
    for i in range(nrows):
        for j in range(ncols):
            ax = axes[i, j]
            ax.set_facecolor("white")

            ax.imshow(
                blocks[i][j],
                origin="upper",
                cmap=cmap,
                norm=norm,
                interpolation="nearest",
                aspect="auto"
            )

            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

            edge_col = green_border_color if (i, j) in highlight else red_border_color
            ax.add_patch(Rectangle(
                (0, 0), 1, 1,
                transform=ax.transAxes,
                fill=False,
                edgecolor=edge_col,
                linewidth=border_lw,
                clip_on=False,
                zorder=10
            ))

            # Top labels: only for the first row
            if i == 0:
                labels = col_labels_top[j]
                label_color = col_group_colors[j]
                sub_w = blocks[i][j].shape[1]
                x_centers = [(k + 0.5) / sub_w for k in range(sub_w)]
                for k, xc in enumerate(x_centers):
                    ax.text(
                        xc, top_y, labels[k],
                        transform=ax.transAxes,
                        ha="left", va="bottom",
                        rotation=45, rotation_mode="anchor",
                        fontsize=label_fs, color=label_color,
                        clip_on=False
                    )

            # Left labels: only for the first column
            if j == 0:
                labels = row_labels_left[i]
                label_color = row_group_colors[i]
                sub_h = blocks[i][j].shape[0]
                y_centers = [1.0 - (k + 0.5) / sub_h for k in range(sub_h)]  # origin='upper'
                for k, yc in enumerate(y_centers):
                    ax.text(
                        left_x, yc, labels[k],
                        transform=ax.transAxes,
                        ha="right", va="center",
                        fontsize=label_fs, color=label_color,
                        clip_on=False
                    )

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
