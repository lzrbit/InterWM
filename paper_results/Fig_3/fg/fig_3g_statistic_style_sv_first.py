import os
import numpy as np
from utils import plot_grouped_style_bar, STYLE_LABELS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR = os.path.join(BASE_DIR, "output_files")
os.makedirs(OUT_DIR, exist_ok=True)

# mean / std per driving style (columns) for each transfer type (rows)
state_mean = np.load(os.path.join(DATA_DIR, "sv_first_state_mean.npy"))
state_std = np.load(os.path.join(DATA_DIR, "sv_first_state_std.npy"))
action_mean = np.load(os.path.join(DATA_DIR, "sv_first_action_mean.npy"))
action_std = np.load(os.path.join(DATA_DIR, "sv_first_action_std.npy"))

group_labels_state = ['SV to Real BV', 'Digital BV to Real BV', 'SV to Digital BV', 'Real BV to Digital BV']
group_labels_action = ['SV to Real BV', 'SV to Digital BV']

# State
plot_grouped_style_bar(
    mean_list=state_mean,
    std_list=state_std,
    group_labels=group_labels_state,
    style_labels=STYLE_LABELS,
    xlabel='Transfer Type',
    ylabel='Value',
    figsize=(8, 6),
    fontsize=20,
    save_path=os.path.join(OUT_DIR, 'fig_3g_statistic_sv_first_state.pdf'),
)

# Action
plot_grouped_style_bar(
    mean_list=action_mean,
    std_list=action_std,
    group_labels=group_labels_action,
    style_labels=STYLE_LABELS,
    xlabel='Transfer Type',
    ylabel='Value',
    figsize=(5, 6),
    fontsize=20,
    save_path=os.path.join(OUT_DIR, 'fig_3g_statistic_sv_first_action.pdf'),
)
