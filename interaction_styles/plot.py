"""Closed-loop cases planned with a competitive and a cooperative interaction style.

    python plot.py

Reads data/<style>/case_<n>.npz and data/maps/case_<n>.npz and writes
    figures/<style>/case_<n>.{pdf,png}   top-down snapshots of one case under one style
    figures/speed/case_<n>.{pdf,png}     speed of the AV under the two styles
    figures/speed_profiles.{pdf,png}       the speed profiles of all cases
Needs numpy, pandas and matplotlib only.
"""
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
FIGS = os.path.join(ROOT, "figures")

DT = 0.1                                   # s per step
TIMES = (1.0, 2.5, 4.0)                    # snapshot times (s)
STYLES = ["competitive", "cooperative"]
LABEL = {"competitive": "Competitive", "cooperative": "Cooperative"}
COLOR = {"competitive": "#C8462B", "cooperative": "#1F5FAD"}
AGENT_COLOR = "#E39B2D"                    # interacting agent

plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 6, "axes.labelsize": 6.5, "axes.titlesize": 6.5,
                     "axes.linewidth": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
                     "pdf.fonttype": 42})


# ----------------------------------------------------------------------------------------- data
def scenario_ids():
    names = [f[:-4] for f in os.listdir(os.path.join(DATA, STYLES[0])) if f.endswith(".npz")]
    return sorted(names, key=lambda n: int(n.split("_")[1]))


def load(folder, sid):
    with np.load(os.path.join(DATA, folder, f"{sid}.npz")) as z:
        return {k: z[k] for k in z.files}


def split(xy, offsets):
    return [xy[offsets[i]:offsets[i + 1]] for i in range(len(offsets) - 1)]


def ego_speed(d):
    """Executed speed of the AV; isolated outliers (> 3 m/s from the 5-step running median) are
    replaced by the median."""
    v = np.hypot(d["ego"][:, 3], d["ego"][:, 4])
    if len(v) >= 5:
        pad = np.pad(v, 2, mode="edge")
        med = np.median(np.stack([pad[i:i + len(v)] for i in range(5)]), axis=0)
        v = np.where(np.abs(v - med) > 3.0, med, v)
    return v


def agent_track(runs, agent_id, horizon=101):
    """Trajectory of one surrounding agent (replayed from the log, identical in all styles)."""
    xy = np.full((horizon, 2), np.nan)
    heading = np.full(horizon, np.nan)
    size = None
    for d in runs:
        for t, i in zip(*np.nonzero(d["ofi_id"] == agent_id)):
            k = int(d["timestep"][t])
            st = d["ofi_state"][t, i]
            xy[k], heading[k], size = st[:2], st[2], (float(st[5]), float(st[6]))
            fut = d["gt_future"][t, i]
            ks = k + 1 + np.arange(len(fut))
            ok = (ks < horizon) & ~np.isnan(fut[:, 0])
            ok &= np.isnan(xy[np.minimum(ks, horizon - 1), 0])
            xy[ks[ok]] = fut[ok]
    miss = np.isnan(heading) & ~np.isnan(xy[:, 0])
    if miss.any():
        v = np.gradient(xy, DT, axis=0)
        heading[miss] = np.arctan2(v[miss, 1], v[miss, 0])
    return None if size is None else {"xy": xy, "heading": heading, "length": size[0], "width": size[1]}


# -------------------------------------------------------------------------------------- drawing
def box(ax, x, y, h, length, width, **kw):
    r = mpatches.Rectangle((x - length / 2, y - width / 2), length, width, **kw)
    r.set_transform(mtransforms.Affine2D().rotate_around(x, y, h) + ax.transData)
    ax.add_patch(r)


def draw_map(ax, m, step):
    for pl in split(m["road_edge_xy"], m["road_edge_offsets"]):
        ax.plot(pl[:, 0], pl[:, 1], color="#4D4D4D", lw=0.8, zorder=1)
    for pl, typ in zip(split(m["road_line_xy"], m["road_line_offsets"]), m["road_line_type"]):
        ax.plot(pl[:, 0], pl[:, 1], color="#C9A227" if typ in (4, 5, 6, 7, 8) else "#9A9A9A", lw=0.5,
                ls=(0, (3, 3)) if typ in (1, 4, 5) else "-", zorder=1)
    for pl in split(m["lane_xy"], m["lane_offsets"]):
        ax.plot(pl[:, 0], pl[:, 1], color="#D9D9D9", lw=0.4, zorder=0)
    for pl in split(m["crosswalk_xy"], m["crosswalk_offsets"]):
        poly = np.vstack([pl, pl[:1]])
        ax.fill(poly[:, 0], poly[:, 1], color="#EDEDED", zorder=0)
    if len(m["signal"]):
        colour = {1: "r", 4: "r", 7: "r", 2: "y", 5: "y", 8: "y", 3: "g", 6: "g"}
        for _, _, s, x, y in m["signal"][m["signal"][:, 0] == step]:
            if int(s) in colour:
                ax.plot(x, y, "o", ms=2.5, color=colour[int(s)], mec="none", zorder=2)


def draw_snapshot(ax, m, d, track, agent_id, t_snap, colour):
    k_last = len(d["ego"]) - 1
    k = min(int(round(t_snap / DT)), k_last)
    draw_map(ax, m, 19 + k)
    for st in d["bg_state"][k]:
        if not np.isnan(st[0]):
            box(ax, st[0], st[1], st[2], st[5], st[6], fc="#E6E6E6", ec="#BDBDBD", lw=0.3, zorder=2)
    for i in np.nonzero(d["ofi_id"][k] >= 0)[0]:
        if int(d["ofi_id"][k, i]) != agent_id:
            st = d["ofi_state"][k, i]
            box(ax, st[0], st[1], st[2], st[5], st[6], fc="#CFCFCF", ec="#8C8C8C", lw=0.3, zorder=2)
    if track is not None:
        xy = track["xy"][:k_last + 1]
        ax.plot(xy[:, 0], xy[:, 1], color=AGENT_COLOR, lw=0.8, alpha=0.7, zorder=3)
        ax.plot(xy[::10, 0], xy[::10, 1], "o", ms=1.6, color=AGENT_COLOR, zorder=3)
        if not np.isnan(xy[k, 0]):
            box(ax, xy[k, 0], xy[k, 1], track["heading"][k], track["length"], track["width"],
                fc=AGENT_COLOR, ec="k", lw=0.4, alpha=0.9, zorder=4)
    e = d["ego"]
    ax.plot(e[:, 0], e[:, 1], color=colour, lw=1.0, zorder=3)
    ax.plot(e[::10, 0], e[::10, 1], "o", ms=1.6, color=colour, zorder=3)
    box(ax, e[k, 0], e[k, 1], e[k, 2], e[k, 5], e[k, 6], fc=colour, ec="k", lw=0.4, alpha=0.9, zorder=4)
    ax.plot(d["plan"][k][:, 0], d["plan"][k][:, 1], color=colour, lw=0.6, ls=(0, (2, 1.5)), zorder=3)
    return k


def plot_snapshots(sid, runs, m, track, agent_id):
    pts = [d["ego"][:, :2] for d in runs.values()]
    if track is not None:
        k = max(len(d["ego"]) for d in runs.values())
        pts.append(track["xy"][:k][~np.isnan(track["xy"][:k, 0])])
    pts = np.vstack(pts)
    centre = (pts.min(0) + pts.max(0)) / 2
    half = max(18.0, 0.5 * np.max(pts.max(0) - pts.min(0)) + 6.0)
    for style, d in runs.items():
        fig, axes = plt.subplots(1, len(TIMES), figsize=(1.75 * len(TIMES), 1.95))
        for ax, t in zip(axes, TIMES):
            k = draw_snapshot(ax, m, d, track, agent_id, t, COLOR[style])
            ax.set_xlim(centre[0] - half, centre[0] + half)
            ax.set_ylim(centre[1] - half, centre[1] + half)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.4)
            ax.text(0.03, 0.97, f"t = {k * DT:.1f} s", transform=ax.transAxes, va="top", ha="left",
                    fontsize=5.5, bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.8))
        handles = [mpatches.Patch(fc=COLOR[style], ec="k", lw=0.4, label=f"AV ({LABEL[style].lower()})"),
                   mpatches.Patch(fc=AGENT_COLOR, ec="k", lw=0.4, label="Interacting agent"),
                   mpatches.Patch(fc="#CFCFCF", ec="#8C8C8C", lw=0.3, label="Other agents")]
        fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=5.5, bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout(rect=(0, 0, 1, 0.93), pad=0.3, w_pad=0.3)
        out = os.path.join(FIGS, style)
        os.makedirs(out, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(out, f"{sid}.{ext}"), dpi=300)
        plt.close(fig)


def draw_speed(ax, runs):
    vmax = 0.0
    for style in STYLES:
        v = ego_speed(runs[style])
        ax.plot(np.arange(len(v)) * DT, v, color=COLOR[style], lw=1.0,
                label=LABEL[style], zorder=3 if style == "competitive" else 2)
        vmax = max(vmax, v.max())
    ax.set_xlim(0, 5)
    ax.set_ylim(0, max(2.0, 1.15 * vmax))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def main():
    sids = scenario_ids()
    key = pd.read_csv(os.path.join(DATA, "cases.csv"))
    key = dict(zip(key.case, key.key_agent_id))
    os.makedirs(os.path.join(FIGS, "speed"), exist_ok=True)

    ncol = 4
    nrow = int(np.ceil(len(sids) / ncol))
    fig_all, axes = plt.subplots(nrow, ncol, figsize=(7.2, 1.55 * nrow + 0.3), squeeze=False)
    for ax_all, sid in zip(axes.flat, sids):
        runs = {s: load(s, sid) for s in STYLES}
        agent_id = int(key[sid])
        plot_snapshots(sid, runs, load("maps", sid), agent_track(list(runs.values()), agent_id), agent_id)

        draw_speed(ax_all, runs)
        ax_all.set_title(sid.replace("_", " ").capitalize(), loc="left", pad=2)
        fig, ax = plt.subplots(figsize=(2.4, 1.8))
        draw_speed(ax, runs)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("AV speed (m/s)")
        ax.legend(loc="best", fontsize=5)
        fig.tight_layout(pad=0.3)
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(FIGS, "speed", f"{sid}.{ext}"), dpi=300)
        plt.close(fig)
        print("saved", sid)

    for ax in axes.flat[len(sids):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("AV speed (m/s)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig_all.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig_all.tight_layout(rect=(0, 0, 1, 0.95), pad=0.3, h_pad=0.6, w_pad=0.6)
    for ext in ("pdf", "png"):
        fig_all.savefig(os.path.join(FIGS, f"speed_profiles.{ext}"), dpi=300)
    plt.close(fig_all)


if __name__ == "__main__":
    main()
