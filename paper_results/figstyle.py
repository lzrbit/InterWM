"""Shared figure style for the revision figures (main-text Fig. 7a,b and Supplementary Fig. S15; Nature layout).

Self-contained: needs only numpy and matplotlib. Text is 6-7 pt Arial (falls back to Liberation Sans /
DejaVu Sans when Arial is not installed); widths follow Nature (120 mm = 1.5 columns, 183 mm = double).
"""
import os
import re

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib import transforms as mtransforms

MM = 1 / 25.4  # inch per mm
WIDTHS = {"single": 89, "1.5": 120, "double": 183}

# colours
INK = "#1A1A1A"        # text, axes, error bars
COBALT = "#1F5FAD"     # InterWM (this work)
GRAPHITE = "#5C6670"   # control
MIST = "#B9C0C7"       # muted / background control
AMBER = "#E39B2D"      # reference lines, 4th series
VERMILION = "#C8462B"  # 5th series
THIS_LW = 1.25         # line width for this work; others use 1.0

RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "Arimo", "DejaVu Sans"],
    "font.size": 6, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic",
    "mathtext.bf": "sans:bold", "mathtext.sf": "sans", "mathtext.default": "regular",
    "axes.linewidth": 0.5, "axes.labelpad": 2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.unicode_minus": True,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.major.size": 2, "ytick.major.size": 2, "xtick.minor.size": 1.2, "ytick.minor.size": 1.2,
    "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "xtick.direction": "out", "ytick.direction": "out",
    "lines.linewidth": 1.0, "lines.markersize": 3, "lines.markeredgewidth": 0.5,
    "patch.linewidth": 0.5, "errorbar.capsize": 1.5, "legend.frameon": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "savefig.dpi": 600, "figure.dpi": 150,
    "figure.constrained_layout.use": True,
    "figure.constrained_layout.h_pad": 0.03, "figure.constrained_layout.w_pad": 0.03,
    "figure.constrained_layout.hspace": 0.04, "figure.constrained_layout.wspace": 0.04,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
    "xtick.color": INK, "ytick.color": INK, "patch.edgecolor": INK,
    "axes.prop_cycle": cycler(color=[COBALT, GRAPHITE, MIST, AMBER]),
}


def use():
    mpl.rcParams.update(RC)


def figure(width="double", height_mm=55, ncols=1, **kw):
    w = WIDTHS[width] if isinstance(width, str) else float(width)
    return plt.subplots(1, ncols, figsize=(w * MM, height_mm * MM), **kw)


def panel_labels(axes, dx_mm=-6.0, dy_mm=1.2):
    for i, ax in enumerate(np.ravel(axes)):
        tr = ax.transAxes + mtransforms.ScaledTranslation(dx_mm * MM, dy_mm * MM, ax.figure.dpi_scale_trans)
        ax.text(0, 1, chr(ord("a") + i), transform=tr, fontsize=8, fontweight="bold",
                va="bottom", ha="left", color=INK)


def end_label(ax, x, y, text, dx_pt=3):
    """Direct label at the end of a curve (instead of a legend box)."""
    ax.annotate(text, (x, y), xytext=(dx_pt, 0), textcoords="offset points", fontsize=6, color=INK,
                va="center", ha="left", annotation_clip=False)


def bar_points(ax, groups, data, colors=None, width=0.62, jitter=0.12, point_size=6, seed=0):
    """Bar = mean, error bar = s.d. (ddof = 1), open circles = individual scenes (jittered)."""
    rng = np.random.default_rng(seed)
    n = len(groups)
    if colors is None:
        colors = [MIST if i % 2 == 0 else GRAPHITE for i in range(n)]
    for i, d in enumerate(data):
        d = np.asarray(d, float)
        m, e = d.mean(), d.std(ddof=1)
        ax.bar(i, m, width, color=colors[i], edgecolor="none", zorder=2)
        ax.errorbar(i, m, yerr=e, color=INK, lw=0.5, capsize=1.5, capthick=0.5, zorder=3)
        ax.scatter(i + rng.uniform(-jitter, jitter, len(d)), d, s=point_size, facecolor="white",
                   edgecolor=INK, linewidth=0.4, zorder=4)
    ax.set_xticks(np.arange(n), groups)
    ax.tick_params(axis="x", length=0)


def save(fig, stem, formats=("pdf", "svg", "png"), dpi=600):
    d = os.path.dirname(stem)
    if d:
        os.makedirs(d, exist_ok=True)
    for fmt in formats:
        p = f"{stem}.{fmt}"
        fig.savefig(p, dpi=dpi if fmt == "png" else None, facecolor="white")
        if fmt == "svg":  # name the font Arial so the SVG opens with Arial in Illustrator
            s = open(p, encoding="utf-8").read()
            for src in ("Liberation Sans", "Arimo", "DejaVu Sans"):
                s = s.replace(src, "Arial")
            s = re.sub(r"font-family:\s*([^;\"]+)",
                       lambda m: "font-family: " + ", ".join(dict.fromkeys(f.strip() for f in m.group(1).split(","))),
                       s)
            open(p, "w", encoding="utf-8").write(s)
