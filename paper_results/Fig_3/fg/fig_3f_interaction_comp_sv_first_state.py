import os
from interaction_comp_plot import plot_interaction_comparison

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "e", "data")
OUT_DIR = os.path.join(BASE_DIR, "output_files")

plot_interaction_comparison(
    prefixes=["sv_first_before", "sv_first_during", "sv_first_after"],
    block_suffixes=['sv_to_real_bv_state', 'digital_bv_to_real_bv_state', 'sv_to_digital_bv_state', 'real_bv_to_digital_bv_state'],
    legend_labels=['SV to Real BV', 'Digital BV to Real BV', 'SV to Digital BV', 'Real BV to Digital BV'],
    stage_labels=["before", "during", "after"],
    ylabel="State Influence",
    data_dir=DATA_DIR,
    save_path=os.path.join(OUT_DIR, "fig_3f_interaction_comp_sv_first_state.pdf"),
)
