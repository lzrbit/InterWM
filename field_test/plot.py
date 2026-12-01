"""Figures of the recorded field-test trajectories.

    python field_test/plot.py            # all runs
    python field_test/plot.py --runs 1 7

Writes figures/trajectories_all.{pdf,png} (paths of the AV and of the human-driven background
vehicle in every run) and figures/run_<nn>.{pdf,png} (path, speeds and distance of one run).
Input: trajectories/run_<nn>.csv. Needs numpy and matplotlib only.
"""
import os
import glob
import argparse

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

HERE = os.path.dirname(os.path.abspath(__file__))
C_AV = '#2a78d6'     # automated vehicle (InterWM planner)
C_BV = '#eb6834'     # background vehicle driven by a recruited driver


def load(path):
    d = np.genfromtxt(path, delimiter=',', names=True)
    return {k: d[k] for k in d.dtype.names}


def style():
    mpl.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 8, 'axes.titlesize': 9, 'legend.fontsize': 7,
        'axes.spines.top': False, 'axes.spines.right': False,
        'pdf.fonttype': 42, 'savefig.bbox': 'tight',
    })


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(out, f'{name}.{ext}'), dpi=300)
    plt.close(fig)
    print('saved', os.path.join(out, name))


def plot_all(files, out):
    n = len(files)
    cols = 6
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(1.6 * cols, 1.6 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis('off')
    for ax, f in zip(axes.flat, files):
        d = load(f)
        ax.axis('on')
        ax.plot(d['av_x_m'], d['av_y_m'], color=C_AV, lw=1.2)
        ax.plot(d['bv_x_m'], d['bv_y_m'], color=C_BV, lw=1.2)
        ax.plot(d['av_x_m'][0], d['av_y_m'][0], 'o', color=C_AV, ms=2.5)
        ax.plot(d['bv_x_m'][0], d['bv_y_m'][0], 'o', color=C_BV, ms=2.5)
        ax.set_aspect('equal')
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(os.path.splitext(os.path.basename(f))[0], fontsize=7)
    fig.legend(handles=[plt.Line2D([], [], color=C_AV, label='AV'),
                        plt.Line2D([], [], color=C_BV, label='Human-driven BV')],
               loc='lower center', ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, out, 'trajectories_all')


def plot_run(f, out):
    d = load(f)
    name = os.path.splitext(os.path.basename(f))[0]
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.8))
    ax = axes[0]
    ax.plot(d['av_x_m'], d['av_y_m'], color=C_AV, lw=1.5, label='AV')
    ax.plot(d['bv_x_m'], d['bv_y_m'], color=C_BV, lw=1.5, label='Human-driven BV')
    ax.plot(d['av_x_m'][0], d['av_y_m'][0], 'o', color=C_AV, ms=3)
    ax.plot(d['bv_x_m'][0], d['bv_y_m'][0], 'o', color=C_BV, ms=3)
    ax.set_aspect('equal'); ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)'); ax.legend(frameon=False)
    ax.set_title('Paths (dots: start)')
    ax = axes[1]
    ax.plot(d['t_s'], d['av_speed_mps'], color=C_AV, label='AV')
    ax.plot(d['t_s'], d['bv_speed_mps'], color=C_BV, label='Human-driven BV')
    ax.set_xlabel('Time (s)'); ax.set_ylabel('Speed (m/s)'); ax.set_title('Speed')
    ax = axes[2]
    ax.plot(d['t_s'], d['distance_m'], color='k')
    ax.set_xlabel('Time (s)'); ax.set_ylabel('Distance (m)'); ax.set_title('Distance between the vehicles')
    fig.suptitle(name, fontsize=9)
    fig.tight_layout()
    save(fig, out, name)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=int, nargs='*', default=None, help='run numbers (default: all)')
    ap.add_argument('--out', default=os.path.join(HERE, 'figures'))
    a = ap.parse_args()
    style()
    files = sorted(glob.glob(os.path.join(HERE, 'trajectories', 'run_*.csv')))
    if a.runs:
        files = [f for f in files if int(os.path.basename(f)[4:6]) in a.runs]
    plot_all(files, a.out)
    for f in files:
        plot_run(f, a.out)
