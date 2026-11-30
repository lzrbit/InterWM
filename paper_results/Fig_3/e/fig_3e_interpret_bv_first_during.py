import os
import numpy as np
from interpret_plot import plot_interpretability_matrix

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR = os.path.join(BASE_DIR, "output_files")
os.makedirs(OUT_DIR, exist_ok=True)

PREFIX = "bv_first_during"


def _load(name):
    return np.load(os.path.join(DATA_DIR, f"{PREFIX}_{name}.npy"))


plot_interpretability_matrix(
    block_2_1=_load("sv_to_real_bv_state"),
    block_2_3=_load("digital_bv_to_real_bv_state"),
    block_3_1=_load("sv_to_digital_bv_state"),
    block_3_2=_load("real_bv_to_digital_bv_state"),
    block_2_4=_load("sv_to_real_bv_action"),
    block_3_4=_load("sv_to_digital_bv_action"),
    save_path=os.path.join(OUT_DIR, f"fig_3e_interpret_{PREFIX}.pdf"),
)
