"""Figures of the InterWM / GameFormer case study.

    python plot.py

Writes figures/Waymo_case_<n>.{pdf,png} (cases/Waymo_case_<n>.json: map, agents, both plans and both
sets of predictions of one frame) and figures/latency_gameformer_vs_interwm.{pdf,png}
(results/latency_{gpu,cpu}.json). Needs numpy and matplotlib only.
"""
import glob
import os, sys, json, argparse
import matplotlib.pyplot as plt
import matplotlib as mpl

# ---- model colours (used in every figure) ----
C_INTERWM = '#2a78d6'        # InterWM
C_GF = '#eb6834'        # GameFormer
C_GT = '#31a354'        # human / ground truth
C_HIST = '#636363'      # ego history

# ---- scene colours ----
SCENE = dict(
    lane='#c8c8c8', road_line='#8a8a8a', road_edge='#404040', crosswalk='#e6e6e6', stop_sign='#d62728',
    agent_top10='#9ecae1',          # neighbours the model predicts (its 10 nearest)
    agent_other='#d9d9d9',          # all other agents
    agent_edge='k',
    pedestrian='#756bb1', cyclist='#e7298a',   # used when --color_by_type
    pred='#6a3d9a',                 # neighbour predictions (None -> use the model colour)
    pred_gt='#525252',              # neighbour ground truth (dotted)
)
LW = dict(lane=0.6, road_line=0.6, road_edge=1.0, plan=2.4, gt=2.2, hist=2.0, pred=1.4, pred_gt=1.0)

MODEL_COLOR = {'InterWM': C_INTERWM, 'GameFormer': C_GF}
MODEL_LABEL = {'InterWM': 'InterWM', 'GameFormer': 'GameFormer'}

FIG_DPI = 300


def apply_style():
    mpl.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8,
        'legend.fontsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
        'axes.spines.top': False, 'axes.spines.right': False,
        'pdf.fonttype': 42, 'ps.fonttype': 42,   # editable text in Illustrator
        'savefig.bbox': 'tight',
    })


HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'results')
DEV_TITLE = {'gpu': 'GPU (RTX 5080)', 'cpu': 'CPU (Ryzen 7 9800X3D, 8 threads)'}


def plot_latency(a):
    apply_style()
    fig, ax = plt.subplots(1, 4, figsize=(a.width, a.width * 0.24))
    for j, dev in enumerate(('gpu', 'cpu')):
        r = json.load(open(os.path.join(DATA, f'latency_{dev}.json')))
        pp = r['InterWM_N10']['mean']
        for i, (D, key, xl) in enumerate(((r['GameFormer_levels_N10'], 'K', 'Level-k depth K (N = 10)'),
                                          (r['GameFormer_agents_K4'], 'N', 'Interacting agents N (K = 4)'))):
            x = ax[2 * j + i]; xs = [int(k) for k in D]
            tot = [D[k]['total']['mean'] for k in D]; dec = [D[k]['game_decoder_total']['mean'] for k in D]
            x.plot(xs, tot, color=C_GF, lw=1.6, marker='o', ms=4, label='GameFormer (total)')
            x.plot(xs, dec, color=C_GF, lw=1.6, ls='--', marker='s', ms=4, label='GameFormer (game decoder)')
            if key == 'K':
                x.axhline(pp, color=C_INTERWM, lw=1.6, label='InterWM (total)')
            else:
                x.plot([10], [pp], marker='*', ms=10, color=C_INTERWM, ls='none', label='InterWM (total, N = 10)')
            x.set_xlabel(xl); x.set_ylabel(f'{dev.upper()} latency (ms)'); x.set_title(DEV_TITLE[dev])
            x.set_ylim(0); x.grid(alpha=.25, lw=.5)
            x.set_xticks(xs if key == 'K' else [1, 5, 10, 20, 32])
    h, l = ax[1].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    os.makedirs(a.out, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(a.out, f'latency_gameformer_vs_interwm.{ext}'), dpi=FIG_DPI)
    print('saved to', a.out)


def plot_cases():
    sys.path.insert(0, os.path.join(HERE, '..'))
    import plot_cases as pc
    args = pc.build_parser().parse_args([])
    pc.apply_style()
    for f in sorted(glob.glob(os.path.join(HERE, 'cases', '*.json'))):
        pc.render(f, args)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(HERE, 'figures'))
    ap.add_argument('--width', type=float, default=7.2, help='width of the latency figure in inches')
    a = ap.parse_args()
    plot_cases()
    plot_latency(a)
