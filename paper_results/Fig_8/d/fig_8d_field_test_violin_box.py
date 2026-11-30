#!/usr/bin/env python3
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "output_files"


NATURE_PALETTE = [
    "#3B4992",  # deep blue
    "#EE0000",  # red
    "#008B45",  # green
    "#631879",  # purple
    "#008280",  # teal
    "#BB0021",  # dark red
    "#5F559B",  # indigo
    "#A20056",  # magenta
]


def ensure_parent_dir(p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)


def load_dict_npy(path: Path) -> Dict[str, np.ndarray]:
    obj = np.load(path, allow_pickle=True)
    d = obj.item() if hasattr(obj, "item") else obj
    if not isinstance(d, dict) or len(d) == 0:
        raise ValueError(f"File does not contain a non-empty dict: {path}")
    return {str(k): np.asarray(v, dtype=float).ravel() for k, v in d.items()}


def parse_methods(s: str, keys: List[str]) -> List[str]:
    if not s.strip():
        return keys
    ms = [m.strip() for m in s.split(",") if m.strip()]
    ms = [m for m in ms if m in keys]
    if not ms:
        raise ValueError("None of the specified methods exist in the loaded dict.")
    return ms


def parse_ylim(s: str) -> Optional[Tuple[float, float]]:
    """
    Parse "ymin,ymax" -> (ymin, ymax)
    Empty string -> None
    """
    if not s or not s.strip():
        return None
    vals = np.fromstring(s, sep=",", dtype=float)
    if vals.size != 2:
        raise ValueError(f"ylim must be 'ymin,ymax', got: {s}")
    return float(vals[0]), float(vals[1])


def robust_ylim(all_data: np.ndarray, pad_ratio: float = 0.05) -> Tuple[float, float]:
    y1, y99 = np.quantile(all_data, [0.01, 0.99])
    if y1 == y99:
        y1, y99 = float(np.min(all_data)), float(np.max(all_data))
        if y1 == y99:
            y1 -= 1.0
            y99 += 1.0
    span = y99 - y1
    return float(y1 - pad_ratio * span), float(y99 + pad_ratio * span)


def plot_violin_box_on_ax(
    ax: plt.Axes,
    d: Dict[str, np.ndarray],
    methods: List[str],
    ylabel: str,
    ylim: Optional[Tuple[float, float]] = None,
) -> None:
    data = [d[m] for m in methods]
    pos = np.arange(1, len(methods) + 1)

    # aesthetics
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", which="both", length=0)
    # ax.grid(axis="y", linestyle="--", alpha=0.35)

    # violin
    v = ax.violinplot(
        data,
        positions=pos,
        widths=0.60,
        showmeans=False,
        showmedians=False,
        showextrema=False,
    )
    for i, body in enumerate(v["bodies"]):
        c = NATURE_PALETTE[i % len(NATURE_PALETTE)]
        body.set_facecolor(c)
        body.set_edgecolor(c)
        body.set_alpha(0.25)
        body.set_linewidth(1.0)

    # box overlay
    bp = ax.boxplot(
        data,
        positions=pos,
        widths=0.26,
        patch_artist=True,
        showmeans=True,
        showfliers=False,
        boxprops=dict(facecolor="white", edgecolor="black", linewidth=1.0),
        medianprops=dict(color="black", linewidth=1.4),
        whiskerprops=dict(color="black", linewidth=1.0),
        capprops=dict(color="black", linewidth=1.0),
        meanprops=dict(marker="o", markerfacecolor="black", markeredgecolor="black", markersize=3.5),
    )

    # recolor outlines per method
    for i in range(len(methods)):
        c = NATURE_PALETTE[i % len(NATURE_PALETTE)]
        bp["boxes"][i].set_edgecolor(c)
        bp["medians"][i].set_color(c)
        bp["whiskers"][2 * i].set_color(c)
        bp["whiskers"][2 * i + 1].set_color(c)
        bp["caps"][2 * i].set_color(c)
        bp["caps"][2 * i + 1].set_color(c)

    # remove x ticks (legend carries method names)
    ax.set_xticks([])
    ax.set_xticklabels([])

    ax.set_ylabel(ylabel)

    # y-limits
    if ylim is not None:
        ax.set_ylim(*ylim)
    else:
        all_vals = np.concatenate(data) if len(data) else np.array([0.0])
        ax.set_ylim(*robust_ylim(all_vals))


def make_legend_handles(methods: List[str]) -> List[Patch]:
    return [
        Patch(facecolor=NATURE_PALETTE[i % len(NATURE_PALETTE)],
              edgecolor=NATURE_PALETTE[i % len(NATURE_PALETTE)],
              alpha=0.25,
              label="InterWM" if m == "EI2B" else m)
        for i, m in enumerate(methods)
    ]


def set_global_style(font: str, fs: int) -> None:
    # 2) unified font size, 3) Arial
    plt.rcParams.update({
        "font.family": font,
        "font.size": fs,
        "axes.titlesize": fs,
        "axes.labelsize": fs,
        "xtick.labelsize": fs - 1,
        "ytick.labelsize": fs - 1,
        "legend.fontsize": fs - 1,
        "axes.linewidth": 1.0,
    })


def main() -> None:
    p = argparse.ArgumentParser("Plot 1x4 Nature-style violin+box with shared top legend.")
    p.add_argument("--acc", type=Path, default=DATA_DIR / "field_test_acceleration_data.npy")
    p.add_argument("--dist", type=Path, default=DATA_DIR / "field_test_distance_data.npy")
    p.add_argument("--jerk", type=Path, default=DATA_DIR / "field_test_jerk_data.npy")
    p.add_argument("--latacc", type=Path, default=DATA_DIR / "field_test_lateral_acceleration_data.npy")
    p.add_argument("--plot", type=Path, default=OUT_DIR / "fig_8d_field_test_violin_box.pdf")

    p.add_argument("--methods", type=str, default="")
    p.add_argument("--no_legend", action="store_true")

    # 2) unified font size, 3) Arial
    p.add_argument("--fs", type=int, default=20, help="Base font size.")
    p.add_argument("--font", type=str, default="Arial", help="Font family, default Arial.")

    # 5) per-panel y limits: "ymin,ymax"
    p.add_argument("--ylim_acc", type=str, default="", help="Acceleration ylim: 'ymin,ymax'")
    p.add_argument("--ylim_dist", type=str, default="", help="Distance ylim: 'ymin,ymax'")
    p.add_argument("--ylim_jerk", type=str, default="3,7", help="Jerk ylim: 'ymin,ymax'")
    p.add_argument("--ylim_latacc", type=str, default="0,1", help="Lateral acc ylim: 'ymin,ymax'")

    # 4) legend placement tuning
    p.add_argument("--legend_y", type=float, default=1.02, help="Legend y anchor (smaller = closer).")
    args = p.parse_args()

    set_global_style(args.font, args.fs)

    d_acc = load_dict_npy(args.acc)
    d_dist = load_dict_npy(args.dist)
    d_jerk = load_dict_npy(args.jerk)
    d_lat = load_dict_npy(args.latacc)

    base_keys = list(d_dist.keys())
    methods = parse_methods(args.methods, base_keys)
    methods = [m for m in methods if (m in d_acc and m in d_dist and m in d_jerk and m in d_lat)]
    if not methods:
        raise ValueError("No common methods across the 4 files (after applying --methods).")

    ylim_acc = parse_ylim(args.ylim_acc)
    ylim_dist = parse_ylim(args.ylim_dist)
    ylim_jerk = parse_ylim(args.ylim_jerk)
    ylim_lat = parse_ylim(args.ylim_latacc)

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5), dpi=200)

    plot_violin_box_on_ax(
        axes[0], d_acc, methods,
        ylabel=r"$\mathrm{Acceleration}/\mathrm{m\cdot s^{-2}}$",
        ylim=ylim_acc
    )
    plot_violin_box_on_ax(
        axes[1], d_dist, methods,
        ylabel=r"$\mathrm{Distance}/\mathrm{m}$",
        ylim=ylim_dist
    )
    plot_violin_box_on_ax(
        axes[2], d_jerk, methods,
        ylabel=r"$\mathrm{Jerk}/\mathrm{m\cdot s^{-3}}$",
        ylim=ylim_jerk
    )
    plot_violin_box_on_ax(
        axes[3], d_lat, methods,
        ylabel=r"$\mathrm{Lat.\ Acc.}/\mathrm{m\cdot s^{-2}}$",
        ylim=ylim_lat
    )


    # shared legend closer to plots
    if not args.no_legend:
        fig.legend(
            handles=make_legend_handles(methods),
            loc="upper center",
            ncol=min(len(methods), 4),
            frameon=False,
            bbox_to_anchor=(0.5, args.legend_y),  # 4) closer than before
            handlelength=1.4,
            columnspacing=1.2,
        )

    # leave compact space for legend only (no title)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])

    ensure_parent_dir(args.plot)
    fig.savefig(args.plot, dpi=300, bbox_inches="tight")  # save BEFORE show
    print(f"[OK] Saved plot to: {args.plot}")
    plt.show()


if __name__ == "__main__":
    main()
