"""Scene figures: map + agents + plans + multi-agent predictions, for the Waymo / AV2 cases.

python plot_cases.py        # draws every case of gameformer/cases and argoverse2/cases into <folder>/figures

Only needs numpy + matplotlib. Input: the released case files; everything is in the
ego frame at the current step: origin = ego centre, +x = ego heading, metres, dt = 0.1 s.
"""
import os, glob, json, argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon
from matplotlib import transforms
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
DEFAULT = sorted(glob.glob(os.path.join(HERE, '*', 'cases', '*.json')))


def A(x):
    return np.asarray(x, float).reshape(-1, 2) if len(x) else np.zeros((0, 2))


def draw_map(ax, mp):
    S, L = SCENE, LW
    for p in mp['crosswalk']:
        ax.add_patch(Polygon(A(p), closed=True, fc=S['crosswalk'], ec='none', zorder=0))
    for p in mp['lane']:
        p = A(p); ax.plot(p[:, 0], p[:, 1], color=S['lane'], lw=L['lane'], ls='--', zorder=1)
    for p in mp['road_line']:
        p = A(p); ax.plot(p[:, 0], p[:, 1], color=S['road_line'], lw=L['road_line'], zorder=1)
    for p in mp['road_edge']:
        p = A(p); ax.plot(p[:, 0], p[:, 1], color=S['road_edge'], lw=L['road_edge'], zorder=1)


def draw_box(ax, x, y, h, l, w, fc, z=3, lw=0.5, alpha=0.9):
    r = Rectangle((x - l / 2, y - w / 2), l, w, fc=fc, ec=SCENE['agent_edge'], lw=lw, alpha=alpha, zorder=z)
    r.set_transform(transforms.Affine2D().rotate_around(x, y, h) + ax.transData)
    ax.add_patch(r)


def panel(ax, d, model, a):
    S, L = SCENE, LW
    col = MODEL_COLOR[model]
    m = d['models'][model]
    draw_map(ax, d['map'])
    top = f'in_{model}_top10'
    for ag in d['agents']:
        if ag['is_ego']:
            continue
        fc = S['agent_top10'] if ag[top] else S['agent_other']
        if a.color_by_type and ag['type'] in ('pedestrian', 'cyclist'):
            fc = S[ag['type']]
        draw_box(ax, ag['x'], ag['y'], ag['heading'], ag['length'], ag['width'], fc)
        if a.agent_history and len(ag['history']) > 1:
            h = A(ag['history']); ax.plot(h[:, 0], h[:, 1], color='#999999', lw=0.8, zorder=2)
    # neighbour predictions vs their ground truth
    for p in m['predictions']:
        g = A(p['gt']); q = A(p['pred'])
        ax.plot(g[:, 0], g[:, 1], color=S['pred_gt'], lw=L['pred_gt'], ls=':', zorder=4,
                label='Neighbour GT' if p is m['predictions'][0] else None)
        ax.plot(q[:, 0], q[:, 1], color=S['pred'] or col, lw=L['pred'], alpha=0.85, zorder=5,
                label='Neighbour prediction' if p is m['predictions'][0] else None)
    # ego
    h = A(d['ego']['history']); ax.plot(h[:, 0], h[:, 1], color=C_HIST, lw=L['hist'], zorder=5)
    g = A(d['ego']['gt_future']); ax.plot(g[:, 0], g[:, 1], color=C_GT, lw=L['gt'], ls='--', zorder=6, label='Human driver (GT)')
    p = np.asarray(m['plan'])[:, :2]; ax.plot(p[:, 0], p[:, 1], color=col, lw=L['plan'], zorder=7, label=f"{MODEL_LABEL[model]} plan")
    draw_box(ax, 0, 0, np.pi / 2 if a.rotate else 0, d['ego']['length'], d['ego']['width'], col, z=8, lw=0.8, alpha=1)
    return m['metrics']


def setup(ax, view, title, rotated):
    xb, xf, yw = view
    if rotated:
        ax.set_xlim(-yw, yw); ax.set_ylim(-xb, xf)
    else:
        ax.set_xlim(-xb, xf); ax.set_ylim(-yw, yw)
    ax.set_aspect('equal')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_linewidth(0.5)
    ax.set_title(title)


def mtext(model, mt):
    return (f"{MODEL_LABEL[model]}\nplan ADE {mt['plan_ADE']:.2f} m · FDE {mt['plan_FDE']:.2f} m\n"
            f"pred ADE {mt['pred_ADE']:.2f} m · collision {'yes' if mt['collision'] else 'no'}")


def render(fn, a):
    d = json.load(open(fn)); meta = d['meta']
    models = [m for m in a.models if m in d['models']]
    if a.rotate:  # ego heading -> up
        rot = lambda p: np.stack([-p[:, 1], p[:, 0]], -1) if len(p) else p
        def R(x): return rot(A(x)).tolist()
        for k in d['map']: d['map'][k] = [R(p) for p in d['map'][k]]
        for ag in d['agents']:
            ag['x'], ag['y'] = -ag['y'], ag['x']; ag['heading'] += np.pi / 2
            ag['history'] = R(ag['history']); ag['gt_future'] = R(ag['gt_future'])
        for k in ('history', 'gt_future'): d['ego'][k] = R(d['ego'][k])
        for m in d['models'].values():
            pl = np.asarray(m['plan']); m['plan'] = np.c_[rot(pl[:, :2]), pl[:, 2:]].tolist()
            for p in m['predictions']: p['pred'] = R(p['pred']); p['gt'] = R(p['gt'])
    if a.layout == 'overlay':
        fig, ax = plt.subplots(figsize=(a.size, a.size))
        txt = []
        for mdl in models:
            txt.append(mtext(mdl, panel(ax, d, mdl, a)))
        setup(ax, a.view, '\n'.join(txt), a.rotate)
        ax.legend(loc='lower left', frameon=True, framealpha=0.85, edgecolor='none')
    else:
        fig, axes = plt.subplots(1, len(models), figsize=(a.size * len(models), a.size), squeeze=False)
        for ax, mdl in zip(axes[0], models):
            mt = panel(ax, d, mdl, a)
            setup(ax, a.view, mtext(mdl, mt), a.rotate)
            ax.legend(loc='lower left', frameon=True, framealpha=0.85, edgecolor='none')
    if not a.no_suptitle:
        fig.suptitle(f"{meta['dataset']} · {meta['category']} · scenario {meta['scenario_id']} · "
                     f"t = {meta['t_sec']:.1f} s (2 s history, 5 s horizon)", fontsize=8)
    fig.tight_layout()
    out = a.out or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(fn))), 'figures')
    os.makedirs(out, exist_ok=True)
    base = os.path.join(out, os.path.splitext(os.path.basename(fn))[0] + ('_' + '_'.join(models) if a.models != ['InterWM', 'GameFormer'] else ''))
    for ext in ('pdf', 'png'):
        fig.savefig(f'{base}.{ext}', dpi=FIG_DPI)
    plt.close(fig)
    print('saved', base)


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument('--files', nargs='*', default=DEFAULT)
    ap.add_argument('--models', nargs='+', default=['InterWM', 'GameFormer'], choices=['InterWM', 'GameFormer'])
    ap.add_argument('--layout', default='side', choices=['side', 'overlay'])
    ap.add_argument('--view', type=float, nargs=3, default=[35, 55, 45], metavar=('BACK', 'FRONT', 'HALF_W'),
                    help='metres behind / ahead of ego and half width (ego frame, heading = +x)')
    ap.add_argument('--rotate', action='store_true', help='draw ego heading pointing up')
    ap.add_argument('--size', type=float, default=3.5, help='panel size in inches')
    ap.add_argument('--color_by_type', action='store_true', help='colour pedestrians / cyclists differently')
    ap.add_argument('--agent_history', action='store_true', help='draw 2 s history trails of all agents')
    ap.add_argument('--no_suptitle', action='store_true')
    ap.add_argument('--out', default=None, help='output folder (default: <benchmark>/figures)')
    return ap


if __name__ == '__main__':
    a = build_parser().parse_args()
    apply_style()
    for f in a.files:
        render(f, a)
