"""Main-text Fig. 7a,b (Supplementary Fig. S19): realised conflict lead time on the 1,000 most
strongly interactive InterHub scenes.

Input : data/conflict_lead_time.csv - one row per scene and planner whose realised conflict point lies within 0-5 s
        (InterWM 1,000, MSPP 888, SG 932 rows; MSPP is shown as "SeqPnP" and SG as "Two-player game").
        Scenes with no conflict within the 5 s horizon (MSPP 112, SG 68) have no row; densities and shares are normalised by N_SCENES = 1,000.
Output: output_files/fig_7ab_conflict_lead_time.{pdf,svg,png}; the plotted statistics are printed.
Run   : python fig_7ab_conflict_lead_time.py      (numpy, pandas, matplotlib)
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import figstyle as fs  # noqa: E402

N_SCENES = 1000   # scenes per planner (normalisation of a and b)
TARGET = 1.5      # target conflict lead time (s)
PLANNERS = ("SG", "MSPP", "InterWM")
COL = {"SG": fs.GRAPHITE, "MSPP": fs.MIST, "InterWM": fs.COBALT}
# display names follow the main text: SG = two-player game baseline, MSPP = SeqPnP baseline
NAME = {"SG": "Two-player game", "MSPP": "SeqPnP", "InterWM": "InterWM"}

df = pd.read_csv(os.path.join(HERE, "data", "conflict_lead_time.csv"))
D = {k: np.sort(df.loc[df.planner == k, "realised_conflict_lead_time_s"].to_numpy()) for k in PLANNERS}
share_ge = {k: 100 * (1 - np.sum(D[k] < TARGET) / N_SCENES) for k in PLANNERS}

fs.use()
fig, axs = fs.figure("1.5", 52, ncols=2, gridspec_kw=dict(width_ratios=[1.0, 1.0]))

# a, probability density (0.5 s bins, normalised by 1,000 scenes)
ax = axs[0]
bins = np.arange(0, 5.0001, 0.5)
for k in ("SG", "MSPP"):
    h, _ = np.histogram(D[k], bins=bins)
    ax.stairs(h / N_SCENES / 0.5, bins, color=COL[k], lw=1.0)
h, _ = np.histogram(D["InterWM"], bins=bins)
ax.stairs(h / N_SCENES / 0.5, bins, color=COL["InterWM"], lw=fs.THIS_LW, fill=True, alpha=0.15)
ax.stairs(h / N_SCENES / 0.5, bins, color=COL["InterWM"], lw=fs.THIS_LW)
ax.axvline(TARGET, color=fs.AMBER, lw=0.75, ls="--")
ax.text(TARGET - 0.08, 0.68, "Target lead\ntime 1.5 s", fontsize=6, va="top", ha="right")
ax.set(xlim=(0, 5), ylim=(0, 0.7), xlabel="Realised conflict lead time (s)", ylabel="Probability density")
ax.set_xticks([0, 1, 2, 3, 4, 5])
for k, (xl, yl) in {"InterWM": (3.05, 0.60), "MSPP": (4.5, 0.15), "SG": (0.72, 0.33)}.items():
    ax.text(xl, yl, NAME[k].replace("Two-player game", "Two-player\ngame"), fontsize=6, ha="left" if k == "InterWM" else "center", va="bottom")

# b, share of scenes whose conflict point is reached within t
ax = axs[1]
for k in PLANNERS:
    v = D[k]
    y = np.arange(1, len(v) + 1) / N_SCENES * 100
    ax.step(np.r_[0, v, 5], np.r_[0, y, y[-1]], where="post", color=COL[k],
            lw=fs.THIS_LW if k == "InterWM" else 1.0)
ax.axvline(TARGET, color=fs.AMBER, lw=0.75, ls="--")
for k in PLANNERS:
    ax.plot([TARGET], [100 - share_ge[k]], marker="o", ms=2.5, color=COL[k], zorder=5)
    fs.end_label(ax, 5, len(D[k]) / N_SCENES * 100 + {"SG": 2.0, "MSPP": -3.0}.get(k, 0.0), NAME[k])
ax.text(3.0, 34, "Scenes with lead time ≥ 1.5 s", fontsize=6, va="bottom")
for r, k in enumerate(("InterWM", "MSPP", "SG")):
    yy = 28 - r * 7
    ax.plot([3.02, 3.32], [yy, yy], color=COL[k], lw=fs.THIS_LW if k == "InterWM" else 1.0)
    ax.text(3.4, yy, f"{NAME[k]}  {share_ge[k]:.1f}%", fontsize=6, va="center")
ax.set(xlim=(0, 5), ylim=(0, 100), xlabel="Realised conflict lead time t (s)",
       ylabel="Scenes with conflict\nwithin t (%)")
ax.set_xticks([0, 1, 2, 3, 4, 5])

fs.panel_labels(axs)
fs.save(fig, os.path.join(HERE, "output_files", "fig_7ab_conflict_lead_time"))
for k in ("InterWM", "MSPP", "SG"):
    print(f"{NAME[k]:16s} rows {len(D[k]):5d}   lead time >= 1.5 s: {share_ge[k]:.1f} %   median {np.median(D[k]):.2f} s")
