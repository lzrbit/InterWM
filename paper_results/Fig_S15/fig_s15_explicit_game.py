"""Supplementary Fig. S15 (panels a, b also in main-text Fig. 7g,h): explicit multi-player game solvers and residuals of
surrogate environment responses (synthetic unsignalised left turns).

Inputs
  data/solvers_time_equilibrium.csv  panels a-b. One row per solver and N_p (20 scenes each; LQ pass: 5 repeats).
                              time_ms_median and its 95 % bootstrap interval (shaded band) -> a;
                              scenes_at_equilibrium_pct (share of scenes with r_eq < 1e-3) -> b.
  data/surrogate_residuals_np3.csv   panels c-d. One row per surrogate and scene at N_p = 3 (30 scenes).
                              Bars: mean +/- s.d.; open circles: scenes.
                              To add InterWM, append rows with surrogate = InterWM (scene, r_phi_m, r_eq);
                              it is then drawn as a fifth, blue bar in c and d.
Output: output_files/fig_s15_explicit_game.{pdf,svg,png}.
Run   : python fig_s15_explicit_game.py      (numpy, pandas, matplotlib)
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import figstyle as fs  # noqa: E402

ab = pd.read_csv(os.path.join(HERE, "data", "solvers_time_equilibrium.csv"))
cd = pd.read_csv(os.path.join(HERE, "data", "surrogate_residuals_np3.csv"))

SOLVERS = ["full_game", "star_game", "pairwise_game", "ego_LP", "LQ_backward_pass"]
COL = dict(full_game=fs.INK, star_game=fs.GRAPHITE, pairwise_game=fs.MIST, ego_LP=fs.AMBER,
           LQ_backward_pass=fs.VERMILION)
LBL = dict(full_game="Full game (oracle)", star_game="Star game", pairwise_game="Pairwise + risk",
           ego_LP="One ego LP", LQ_backward_pass="LQ backward pass")
SURR = ["oracle", "pairwise_game", "star_game", "non_responsive", "InterWM"]
SURR_LBL = dict(oracle="Oracle", pairwise_game="Pair-\nwise", star_game="Star", non_responsive="Non-\nresp.",
                InterWM="Inter-\nWM")


def end_labels_spread(ax, items, log=False, min_sep=0.055):
    """Direct end labels, pushed apart vertically (axis fraction) so that they do not overlap."""
    ymin, ymax = ax.get_ylim()
    to_f = (lambda y: (np.log10(y) - np.log10(ymin)) / (np.log10(ymax) - np.log10(ymin))) if log else \
        (lambda y: (y - ymin) / (ymax - ymin))
    from_f = (lambda f: 10 ** (np.log10(ymin) + f * (np.log10(ymax) - np.log10(ymin)))) if log else \
        (lambda f: ymin + f * (ymax - ymin))
    items = sorted(items, key=lambda it: it[1])
    f = [to_f(y) for _, y, _ in items]
    for i in range(1, len(f)):
        f[i] = max(f[i], f[i - 1] + min_sep)
    over = f[-1] - 1.0
    if over > 0:
        f = [v - over for v in f]
    for (x, _, txt), v in zip(items, f):
        fs.end_label(ax, x, from_f(v), txt)


groups = [g for g in SURR if (cd.surrogate == g).any()]
# panels c-d get more width once the InterWM bar is added
ratios = [1.25, 1.05, 0.9, 0.9] if len(groups) <= 4 else [1.1, 0.95, 1.05, 1.05]

fs.use()
fig, axs = fs.figure("double", 55, ncols=4, gridspec_kw=dict(width_ratios=ratios))

# a, time per planning cycle against N_p (log scale; band = 95 % bootstrap interval of the median)
ax = axs[0]
items = []
for m in SOLVERS:
    a = ab[ab.solver == m].sort_values("n_p")
    ax.fill_between(a.n_p, a.time_ms_ci95_lo, a.time_ms_ci95_hi, color=COL[m], alpha=0.15, lw=0)
    ax.plot(a.n_p, a.time_ms_median, color=COL[m], lw=1.25 if m == "full_game" else 1.0, marker="o", ms=2.2,
            ls="--" if m in ("ego_LP", "LQ_backward_pass") else "-")
    items.append((a.n_p.iloc[-1], a.time_ms_median.iloc[-1], LBL[m]))
ax.set_yscale("log")
ax.set(xlabel=r"Surrounding agents $N_\mathrm{p}$", ylabel="Time per planning cycle (ms)")
ax.set_xticks([1, 2, 3, 5, 7, 10]); ax.set_xlim(0.8, 10.3)
end_labels_spread(ax, items, log=True)

# b, share of scenes at a first-order equilibrium (key in the empty upper right, so that no label
#    crosses the steep drops between N_p = 2 and 3)
ax = axs[1]
for r, m in enumerate(["full_game", "star_game", "pairwise_game"]):
    a = ab[ab.solver == m].sort_values("n_p")
    lw = 1.25 if m == "full_game" else 1.0
    ax.plot(a.n_p, a.scenes_at_equilibrium_pct, color=COL[m], lw=lw, marker="o", ms=2.2)
    yy = 97 - r * 9
    ax.plot([4.4, 5.3], [yy, yy], color=COL[m], lw=lw)
    ax.text(5.5, yy, LBL[m], fontsize=6, va="center")
ax.set(xlabel=r"Surrounding agents $N_\mathrm{p}$", ylabel="Scenes at a first-order\nequilibrium (%)",
       ylim=(0, 105))
ax.set_xticks([1, 2, 3, 5, 7, 10]); ax.set_xlim(0.8, 10.3)

# c-d, residuals of the surrogate responses at N_p = 3
colors = [fs.COBALT if g == "InterWM" else (fs.MIST if i % 2 == 0 else fs.GRAPHITE) for i, g in enumerate(groups)]
for ax, col, ylab in [(axs[2], "r_phi_m", r"Response residual $r_\Phi$ (m), $N_\mathrm{p}=3$"),
                      (axs[3], "r_eq", r"Exploitability $r_\mathrm{eq}$, $N_\mathrm{p}=3$")]:
    fs.bar_points(ax, [SURR_LBL[g] for g in groups], [cd.loc[cd.surrogate == g, col].to_numpy() for g in groups],
                  colors=colors)
    ax.set_ylabel(ylab)

fs.panel_labels(axs)
fs.save(fig, os.path.join(HERE, "output_files", "fig_s15_explicit_game"))
print(cd.groupby("surrogate", sort=False)[["r_phi_m", "r_eq"]].median().round(3))
