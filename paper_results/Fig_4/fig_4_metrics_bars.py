import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR = os.path.join(BASE_DIR, "output_files")


# =========================
# Fixed palette (one colour per method)
# =========================
def method_palette(n: int):
    palette = [
        "#3B4992",  # deep blue
        "#EE0000",  # red
        "#008B45",  # green
        "#631879",  # purple
        "#2029B1",
    ]
    return [palette[i % len(palette)] for i in range(n)]


# =========================
# Common tick formatter: ~3 significant digits
# =========================
def fmt_3digits(y, _):
    if np.isclose(y, 0.0):
        return "0"
    ay = abs(y)
    if ay < 10:
        return f"{y:.2f}"
    elif ay < 100:
        return f"{y:.1f}"
    else:
        return f"{y:.0f}"


# =========================
# Bar plot (mean + std) over experiment repeats
# =========================
def plot_bar_with_repeats(
    repeats,
    labels,
    y_lim=(0.0, 1.0),
    ylabel=None,
    save_path=None,
    err_mode="std",
    show_values=False,
    fig_size=(4, 2.0),
    bar_alpha=0.25,
    edge_alpha=0.6,
):
    repeats = np.asarray(repeats, dtype=float)  # (R, N)
    if repeats.ndim != 2:
        raise ValueError(f"repeats must be 2D (num_repeats, num_methods), got {repeats.shape}")
    R, N = repeats.shape
    if len(labels) != N:
        raise ValueError(f"labels length({len(labels)}) must equal N({N})")

    ddof = 1 if R > 1 else 0
    mean = repeats.mean(axis=0)
    var = repeats.var(axis=0, ddof=ddof)
    std = np.sqrt(var)

    if err_mode == "std":
        yerr = std
    elif err_mode == "var":
        yerr = var
    elif err_mode == "sem":
        yerr = std / np.sqrt(max(R, 1))
    else:
        raise ValueError("err_mode must be one of: 'std', 'var', 'sem'")

    mpl.rcParams.update({
        "figure.figsize": fig_size,
        "figure.dpi": 300,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.linewidth": 0.6,
        "axes.labelsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    colors = method_palette(N)
    x = np.arange(N)

    # hide errorbar when std == 0
    yerr_plot = np.asarray(yerr, dtype=float).copy()
    yerr_plot[np.isclose(std, 0.0)] = np.nan

    fig, ax = plt.subplots()

    # remove x tick labels completely
    ax.set_xticks(x)
    ax.set_xticklabels([])
    ax.tick_params(axis="x", which="both", length=0)

    # bars: low face alpha + same-colour outline (more opaque)
    facecolors = [mpl.colors.to_rgba(c, bar_alpha) for c in colors]
    edgecolors = [mpl.colors.to_rgba(c, edge_alpha) for c in colors]

    bars = ax.bar(
        x,
        mean,
        width=0.45,
        color=facecolors,
        edgecolor=edgecolors,
        linewidth=1,
        zorder=3,
    )

    ax.errorbar(
        x, mean, yerr=yerr_plot,
        fmt="none",
        ecolor="0.25",
        elinewidth=1,
        capsize=3.5,
        capthick=0.8,
        zorder=4,
    )

    if ylabel is not None:
        ax.set_ylabel(ylabel)

    ax.set_ylim(*y_lim)
    ax.yaxis.set_ticks(np.linspace(y_lim[0], y_lim[1], 6))
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_3digits))

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # annotate bars whose mean == 0 with "human"
    if show_values:
        y0, y1 = ax.get_ylim()
        dy = 0.02 * (y1 - y0)
        for b in bars:
            h = b.get_height()
            if np.isclose(h, 0.0):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    h + dy,
                    "human",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    zorder=5,
                )

    plt.tight_layout()

    if save_path is not None:
        d = os.path.dirname(save_path)
        if d:
            os.makedirs(d, exist_ok=True)
        plt.savefig(save_path)

    stats = {"mean": mean, "var": var, "std": std, "R": R}
    return fig, ax, stats


# =========================
# Line plot: x = horizons, one line per method, error = std
# =========================
def plot_methods_over_horizons(
    repeats_list,                     # list of repeats arrays, each (R, N)
    horizon_labels,                   # e.g. ("1s","3s","5s") or ("3s","5s","10s")
    method_labels=None,               # length N; legend optional
    y_lim=(0.0, 1.0),
    ylabel=None,
    save_path=None,
    fig_size=(2.8, 2.0),
    bar_alpha=0.25,
    edge_alpha=0.6,
    markersize=2,
):
    mpl.rcParams.update({
        "figure.figsize": fig_size,
        "figure.dpi": 300,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.linewidth": 0.6,
        "axes.labelsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    reps = []
    for rep in repeats_list:
        rep = np.asarray(rep, dtype=float)
        if rep.ndim != 2:
            raise ValueError(f"each repeats must be 2D (R, N), got {rep.shape}")
        reps.append(rep)

    H = len(reps)
    if len(horizon_labels) != H:
        raise ValueError(f"horizon_labels length({len(horizon_labels)}) must equal number of horizons({H})")

    N = reps[0].shape[1]
    for k in range(1, H):
        if reps[k].shape[1] != N:
            raise ValueError(f"N mismatch among horizons: {reps[0].shape} vs {reps[k].shape}")
    if method_labels is not None and len(method_labels) != N:
        raise ValueError(f"method_labels length({len(method_labels)}) must equal N({N})")

    means = []
    stds = []
    for rep in reps:
        ddof = 1 if rep.shape[0] > 1 else 0
        means.append(rep.mean(axis=0))
        stds.append(rep.std(axis=0, ddof=ddof))
    means = np.stack(means, axis=0)  # (H, N)
    stds = np.stack(stds, axis=0)    # (H, N)

    x = np.arange(H)

    fig, ax = plt.subplots()

    ax.set_ylim(*y_lim)
    ax.yaxis.set_ticks(np.linspace(y_lim[0], y_lim[1], 6))
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_3digits))

    ax.set_xticks(x)
    ax.set_xticklabels(list(horizon_labels))
    ax.tick_params(axis="x", which="both", length=0)

    base_colors = method_palette(N)
    line_colors = [mpl.colors.to_rgba(c, edge_alpha) for c in base_colors]
    marker_fc = [mpl.colors.to_rgba(c, bar_alpha) for c in base_colors]

    for i in range(N):
        ys = means[:, i]
        yerr_i = stds[:, i].astype(float).copy()
        yerr_i[np.isclose(yerr_i, 0.0)] = np.nan  # std=0 -> no errorbar

        ax.errorbar(
            x, ys, yerr=yerr_i,
            fmt='-o',
            linewidth=1.2,
            markersize=markersize,
            color=line_colors[i],
            markerfacecolor=marker_fc[i],
            markeredgecolor=line_colors[i],
            markeredgewidth=1.0,
            ecolor=line_colors[i],
            elinewidth=1,
            capsize=3.5,
            capthick=0.8,
            zorder=3,
        )

    if ylabel is not None:
        ax.set_ylabel(ylabel)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()

    if save_path is not None:
        d = os.path.dirname(save_path)
        if d:
            os.makedirs(d, exist_ok=True)
        plt.savefig(save_path)

    return fig, ax, {"means": means, "stds": stds}


# =========================
# Build all figures from the per-metric .npy files in data/
# =========================
def main():
    ERR_MODE = "std"
    os.makedirs(OUT_DIR, exist_ok=True)

    names_4 = ["SeqPnP", "two-player", "multi-player", "EI2B"]
    names_5 = ["SeqPnP", "two-player", "multi-player", "Human", "EI2B"]

    ACC = r"$\mathrm{Acceleration}/\mathrm{m\cdot s^{-2}}$"
    JERK = r"$\mathrm{Jerk}/\mathrm{m\cdot s^{-3}}$"
    LAT_ACC = r"$\mathrm{Lat.\ Acc.}/\mathrm{m\cdot s^{-2}}$"

    def load(stem):
        return np.load(os.path.join(DATA_DIR, stem + ".npy"))

    # (data/output stem, ylabel, y_lim, method labels)
    bar_jobs = [
        # open-loop trajectory prediction (ego plan ADE)
        ("open_loop_trajectory_prediction_plan_1s", "ADE/m", (0.1, 0.22), names_4),
        ("open_loop_trajectory_prediction_plan_3s", "ADE/m", (1.2, 1.6), names_4),
        ("open_loop_trajectory_prediction_plan_5s", "ADE/m", (3.7, 4.3), names_4),
        # open-loop surrounding-agent prediction
        ("open_loop_surround_trajectory_prediction_ADE", "ADE/m", (0.8, 1.0), names_4),
        ("open_loop_surround_trajectory_prediction_FDE", "FDE/m", (1.9, 2.5), names_4),
        # open-loop motion planning
        ("open_loop_motion_planning_collision", "Collision rate/%", (0, 10), names_5),
        ("open_loop_motion_planning_red_light", "Red light rate/%", (0, 3.2), names_5),
        ("open_loop_motion_planning_off_road", "Off road rate/%", (0, 10), names_5),
        ("open_loop_motion_planning_acc", ACC, (0.2, 0.8), names_5),
        ("open_loop_motion_planning_jerk", JERK, (0.2, 2.0), names_5),
        ("open_loop_motion_planning_lat_acc", LAT_ACC, (0, 1.0), names_5),
        ("open_loop_motion_planning_time", "Computation time/ms", (0, 500), names_5),
        # close-loop trajectory prediction (ego plan FDE)
        ("close_loop_trajectory_prediction_plan_3s", "FDE/m", (0, 9), names_4),
        ("close_loop_trajectory_prediction_plan_5s", "FDE/m", (4, 11), names_4),
        ("close_loop_trajectory_prediction_plan_10s", "FDE/m", (11, 15), names_4),
        # close-loop motion planning
        ("close_loop_motion_planning_collision", "Collision rate/%", (0, 40), names_5),
        ("close_loop_motion_planning_off_road", "Off road rate/%", (0, 20), names_5),
        ("close_loop_motion_planning_travel_distance", "Travel distance/m", (0, 90), names_5),
        ("close_loop_motion_planning_acc", ACC, (0.4, 1.0), names_5),
        ("close_loop_motion_planning_jerk", JERK, (3, 5), names_5),
        ("close_loop_motion_planning_lat_acc", LAT_ACC, (0.1, 0.4), names_5),
    ]

    for stem, ylabel, y_lim, labels in bar_jobs:
        fig, ax, stats = plot_bar_with_repeats(
            repeats=load(stem),
            labels=labels,
            y_lim=y_lim,
            ylabel=ylabel,
            save_path=os.path.join(OUT_DIR, stem + ".pdf"),
            err_mode=ERR_MODE,
            show_values=True,
            fig_size=(2.3, 2.0),
            bar_alpha=0.25,
            edge_alpha=0.6,
        )
        print(f"[Saved] {stem}.pdf")
        plt.close(fig)

    # Line plot: open-loop horizons (1s, 3s, 5s)
    plot_methods_over_horizons(
        repeats_list=[
            load("open_loop_trajectory_prediction_plan_1s"),
            load("open_loop_trajectory_prediction_plan_3s"),
            load("open_loop_trajectory_prediction_plan_5s"),
        ],
        horizon_labels=("1s", "3s", "5s"),
        method_labels=names_4,
        y_lim=(0.0, 4.6),
        ylabel="FDE/m",
        save_path=os.path.join(OUT_DIR, "open_loop_trajectory_prediction_plan_line_by_method.pdf"),
        fig_size=(2.3, 2.0),
        bar_alpha=0.25,
        edge_alpha=0.6,
        markersize=2,
    )
    print("[Saved] open_loop_trajectory_prediction_plan_line_by_method.pdf")
    plt.close("all")

    # Line plot: close-loop horizons (3s, 5s, 10s)
    plot_methods_over_horizons(
        repeats_list=[
            load("close_loop_trajectory_prediction_plan_3s"),
            load("close_loop_trajectory_prediction_plan_5s"),
            load("close_loop_trajectory_prediction_plan_10s"),
        ],
        horizon_labels=("3s", "5s", "10s"),
        method_labels=names_4,
        y_lim=(2.0, 15.0),
        ylabel="FDE/m",
        save_path=os.path.join(OUT_DIR, "close_loop_trajectory_prediction_plan_line_by_method.pdf"),
        fig_size=(2.3, 2.0),
        bar_alpha=0.25,
        edge_alpha=0.6,
        markersize=2,
    )
    print("[Saved] close_loop_trajectory_prediction_plan_line_by_method.pdf")
    plt.close("all")


if __name__ == "__main__":
    main()
