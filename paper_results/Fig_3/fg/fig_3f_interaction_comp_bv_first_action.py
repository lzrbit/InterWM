import os
from interaction_comp_plot import plot_interaction_comparison

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "e", "data")
OUT_DIR = os.path.join(BASE_DIR, "output_files")

plot_interaction_comparison(
    prefixes=["bv_first_before", "bv_first_during", "bv_first_after"],
    block_suffixes=['sv_to_real_bv_action', 'sv_to_digital_bv_action'],
    legend_labels=['SV to Real BV', 'SV to Digital BV'],
    stage_labels=["before", "during", "after"],
    ylabel="Action Influence",
    data_dir=DATA_DIR,
    save_path=os.path.join(OUT_DIR, "fig_3f_interaction_comp_bv_first_action.pdf"),
)
