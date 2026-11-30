# Paper results — figure source data & plotting scripts

This folder contains the raw data and the plotting scripts that reproduce the
paper figures. Each figure panel lives in its own folder and follows the same
layout:

- `data/` — the input arrays (`.npy`) for that panel;
- `output_files/` — the generated figures (created when the script runs);
- one `fig_<n><panel>_*.py` script per panel (plus small shared renderers).

All scripts are self-contained and only need `numpy` + `matplotlib` (Fig. 3c also
needs `scipy`). They can be run headless:

```bash
cd paper_results/Fig_3/cd
MPLBACKEND=Agg python3 fig_3c_style_distribution.py
```

Each script writes its figure(s) into the sibling `output_files/` directory.

---

## Fig. 3 — Interaction styles and the learned interactive dynamics

| Panel | Script(s) | What it shows |
|-------|-----------|---------------|
| 3c | `Fig_3/cd/fig_3c_style_distribution.py` | Scatter + KDE of (relative distance, velocity) for five driving styles, from strong competition to strong cooperation. |
| 3d | `Fig_3/cd/fig_3d_style_lines.py` | Mean ± std of relative distance and velocity across the five styles. |
| 3e | `Fig_3/e/fig_3e_interpret_{bv,sv}_first_{before,during,after}.py` | Heatmaps of the learned interaction-matrix blocks (the `(A, B)` world model) for the BV-first / SV-first interaction order, at the *before / during / after* stages. |
| 3f | `Fig_3/fg/fig_3f_interaction_comp_{bv,sv}_first_{state,action}.py` | Bar charts comparing the state / action influence of each transfer type across stages. |
| 3g | `Fig_3/fg/fig_3g_statistic_style_sv_first.py` | Grouped per-style statistics of the SV-first transfers. |

`Fig_3/e/interpret_plot.py`, `Fig_3/fg/interaction_comp_plot.py` and
`Fig_3/fg/utils.py` are shared renderers imported by the panel scripts. The
`Fig_3/fg` interaction-comparison scripts read the block data from `Fig_3/e/data/`.

## Fig. 4 — Open-loop and closed-loop benchmark

`Fig_4/fig_4_metrics_bars.py` produces all Fig. 4 panels (23 figures): trajectory
prediction (ADE / FDE at several horizons) and motion-planning metrics (collision
rate, red-light / off-road rate, acceleration, jerk, lateral acceleration,
computation time, travel distance), each over five experiment repeats and compared
across methods. The data keys are `SeqPnP`, `two-player` (two-player game), `multi-player`
(the pairwise game with risk selection of the paper), `Human` and `EI2B` (InterWM). Data: `Fig_4/data/<metric>.npy`.

## Fig. 6 — Behaviour metrics across driving styles

`Fig_6/fig_6_style_metrics_bars.py` plots five safety / comfort metrics (collision
rate, red-light violation, off-road, longitudinal and lateral acceleration) across
the five cooperation–competition styles. Data: `Fig_6/data/<metric>.npy`
(each holds `[mean, std]`).

## Fig. 8 — Digital-twin field test

| Panel | Script | What it shows |
|-------|--------|---------------|
| 8c | `Fig_8/c/fig_8c_feature_distributions.py` | Distributions of AV speed, BV speed and inter-vehicle distance, grouped into *AV goes first* vs *AV yields*. Data: `Fig_8/c/data/av_goes_first/` and `Fig_8/c/data/av_yields/`. |
| 8d | `Fig_8/d/fig_8d_field_test_violin_box.py` | Violin + box plots of four field-test metrics (acceleration, distance, jerk, lateral acceleration) per method. Data: `Fig_8/d/data/field_test_*_data.npy`. |

## Fig. 7a,b and Supplementary Fig. S15

Both scripts use the shared style in `figstyle.py` (Nature widths, 6–7 pt Arial with a metric-compatible
fallback) and need `numpy`, `pandas` and `matplotlib`.

| Figure | Script | What it shows |
|--------|--------|---------------|
| Main-text Fig. 7a,b (Supplementary Fig. S19) | `Fig_7ab/fig_7ab_conflict_lead_time.py` | Realised conflict lead time of InterWM, SeqPnP and a two-player game planner on the 1,000 most strongly interactive InterHub scenes: probability density (a) and cumulative share of scenes (b); target lead time 1.5 s. |
| Supplementary Fig. S15 (a, b also main-text Fig. 7g,h) | `Fig_S15/fig_s15_explicit_game.py` | Explicit multi-player game solvers on synthetic unsignalised left turns: time per planning cycle (a) and share of scenes at a first-order equilibrium (b) versus the number of surrounding agents; response residual (c) and exploitability (d) of surrogate environment responses at N_p = 3. |

**Fig_7ab/data/conflict_lead_time.csv** — `planner` (InterWM / MSPP = SeqPnP / SG = two-player game),
`realised_conflict_lead_time_s`. One row per scene and planner whose conflict point lies within 0–5 s
(InterWM 1,000, MSPP 888, SG 932 rows); scenes without a conflict in the 5 s horizon have no row and
are counted as exceeding the target. Densities and shares are normalised by 1,000 scenes per planner.
The per-scene values were recovered from the vector graphic of the corresponding thesis figure (the
re-plotted histogram matches the original bar heights to three decimals); the simulation logs are not
included. The script prints the shares with lead time ≥ 1.5 s (96.4 / 88.8 / 78.5 %) and the medians
(2.84 / 2.57 / 2.21 s).

**Fig_S15/data/solvers_time_equilibrium.csv** — `solver` (`full_game` = oracle, `star_game`,
`pairwise_game` = pairwise game with risk selection, `ego_LP` = single ego best-response LP,
`LQ_backward_pass` = one backward pass of the LQ feedback-Nash recursion), `n_p`, `scenes`
(20 per point, 5 repeats for the LQ pass), median time per planning cycle with its 95 % bootstrap
interval (40 best-response iterations, single-threaded Python), and the share of scenes reaching a
first-order equilibrium (r_eq < 1e-3).

**Fig_S15/data/surrogate_residuals_np3.csv** — `surrogate` (`oracle` = re-solved response, i.e. the
equilibrium-selection noise floor, `pairwise_game`, `star_game`, `non_responsive` = constant velocity),
`scene` (30 scenes at N_p = 3), response residual `r_phi_m` (m) and exploitability `r_eq`. Bars show
mean ± s.d., circles individual scenes; the script prints the medians. Rows with
`surrogate = InterWM` are drawn as an additional bar when present.
