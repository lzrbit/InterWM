# InterWM: Interactive World Model for Proactive Behaviour Planning

Code for our paper **Proactive behaviour planning through interactive world model for safe mobility with mixed autonomy**.


## 1. Installation

We recommend Python **3.8** or **3.9** and a CUDA-capable GPU for training.

```bash
conda create -n interwm python=3.9
conda activate interwm
pip install -r requirements.txt
```

### CommonOcean Drivability Checker (feasibility checker)

`data_process_step_2.py` and `feasibility_utils.py` reconstruct the ego control
sequence from the ground-truth trajectory with the **CommonOcean Drivability
Checker** (the `commonocean_dc` package, which ships compiled C++ extensions and
is *not* on PyPI). Install it from source (version **2023.1**, BSD licence,
TU Munich):

- Project page: <https://commonocean.cps.cit.tum.de/commonocean-dc>
- Based on the [CommonRoad Drivability Checker](https://gitlab.lrz.de/tum-cps/commonroad-drivability-checker).

```bash
# inside the cloned drivability-checker source tree (Python 3.8/3.9)
pip install -e .
```

The vessel dynamics are re-parameterised as a vehicle at runtime via
`utils/vehicle_parameters.py`, so no modification of the checker is required.

> This step is only needed for **data processing (step 2)** and for the ego
> control initialisation in **closed-loop evaluation**. Training and open-loop
> prediction do not need it.

### Waymo Open Dataset API

`waymo-open-dataset-tf-2-11-0==1.6.0` (in `requirements.txt`) provides the
`scenario_pb2` protobuf used to parse the raw scenarios.

---

## 2. Data download

Download the **Waymo Open Motion Dataset** from the official website:

- <https://waymo.com/open/data/motion/>

We use the **scenario protos** from the `training_20s` split (20-second
scenarios). After accepting the licence and downloading the TFRecord shards,
place them under:

```
./data/training_20s/
```

(Any directory works; pass it via `--load_path` / `--test_set`.)

---

## 3. Data processing

Processing has two steps.

**Step 1 — parse scenarios into per-sample tensors.**
Each 20s scenario is sliced into 7s windows (2s history + 5s future at 0.1s) and
saved as `.npz` (ego, neighbours, map lanes/crosswalks, reference line, ground
truth).

```bash
python data_process_step_1.py \
    --load_path ./data/training_20s \
    --save_path ./data/waymo_processed_step_1
```

**Step 2 — feasibility filtering + ego-control reconstruction.**
Infeasible ego trajectories are dropped and the reconstructed
`(acceleration, yaw_rate)` control is appended; outputs are written with a
`u_ego_` prefix.

```bash
python data_process_step_2.py
```

`data_process_step_2.py` reads its input/output paths from the `orig_dir` /
`processed_dir` variables near the top of the file (defaults:
`./data/waymo_processed_step_1` → `./data/waymo_processed_step_2`). Edit them if
your layout differs.

---

## 4. Model training

```bash
python train_dynamic.py \
    --name my_experiment \
    --train_set ./data/waymo_processed_step_2 \
    --batch_size 64 \
    --learning_rate 2e-4 \
    --train_epochs 20 \
    --device cuda
```

The processed files are split 90 / 10 over clips into a training set and a held-out set
(seed 42); the model reported in the paper is trained for 20 epochs. Checkpoints
(`model_{epoch}.pth`), the training log (`train.log`, `train_log.csv`), the
file split, and trajectory plots are written to `./training_log/{name}/`.

---

## 5. Evaluation

### Open-loop (trajectory prediction)

Open-loop prediction metrics (**minADE / minFDE**) over the multi-modal output
are computed on the validation split during every epoch of `train_dynamic.py`
and logged as `val-predictorADE` / `val-predictorFDE` in
`training_log/{name}/train_log.csv`. To evaluate on a held-out set, point
`--train_set` at it (the 90/10 split still applies) or reuse the validation
file list saved in `selected_files_val.txt`.

`planner_api.py` is the single entry point to the InterWM planner: every
script that runs the world model or the MPC planner (the command below and
`closed_loop_eval.py`) calls it, and none builds the network or the MPC problem
itself. It provides `load_predictor` (trained world model), `query_world_model`
(per-step `(A, B)` matrices, mode scores and neighbour predictions of one frame),
`plan_step` (one MPC plan of the ego vehicle against the neighbour responses
predicted by `(A, B)`) and `planner_api` (`query_world_model` on one processed
sample). For single-scene inference and to inspect the learned world-model
matrices:

```bash
python planner_api.py \
    --valid_sample_path ./data/waymo_processed_step_2/u_ego_<scenario>_<t>.npz \
    --model_path training_log/my_experiment/model_20.pth \
    --device cuda
```

### Closed-loop (MPC-in-the-loop)

`closed_loop_eval.py` runs a closed-loop simulation through `planner_api.py`: at
each step `query_world_model` produces `(A, B)`, `plan_step` lets the MPC plan the ego control against the predicted neighbour
reactions, the ego executes one step, and the scene is re-observed. Collisions
and off-route events are logged; rendered frames and an `.mp4` animation are
saved to `./testing_log/{name}/`.

```bash
python closed_loop_eval.py \
    --name my_experiment \
    --test_set ./data/training_20s \
    --model_path training_log/my_experiment/model_20.pth \
    --device cuda
```

---

## 6. Open-loop planner and benchmarks

[`open_loop/`](open_loop/README.md) contains the joint ego planner / neighbour
predictor used for the open-loop benchmarks, trained end-to-end with a
differentiable planner, together with its training and evaluation scripts and
the released weights (`open_loop/checkpoints/interwm_openloop.pth`). The WOMD
clips used for its training and validation, and their statistics, are listed in
[`open_loop/data_split/`](open_loop/data_split/README.md).

[`benchmarks/`](benchmarks/README.md) contains the case study of InterWM and
GameFormer on WOMD scenes that are disjoint from the training set, the run time of
GameFormer's level-k game decoder, and zero-shot cases on Argoverse 2, with the case
files; `python benchmarks/plot_cases.py` draws every case and `python benchmarks/gameformer/plot.py`
the GameFormer cases with the run-time figure.

[`interaction_styles/`](interaction_styles/) contains closed-loop cases on eight WOMD
scenarios planned with a competitive and a cooperative interaction style
(`data/competitive`, `data/cooperative`). `python interaction_styles/plot.py`
draws the scene snapshots of every case under each style and the speed profiles of the AV.

---

## 7. Field-test trajectories

[`field_test/`](field_test/README.md) contains the recorded trajectories of the 30
valid digital-twin field tests: the automated vehicle running the InterWM planner
and the background vehicle driven by a recruited driver, at 10 Hz in a local
metric frame. `python field_test/plot.py` draws every run.

---

## 8. Paper figures

The raw data and plotting scripts for the figures in the paper (Fig. 3, 4, 6, 7a,b, 8,
and Supplementary Fig. S15) live in [`paper_results/`](paper_results/README.md). Each panel has its own
`data/` (inputs) and `output_files/` (generated figures); see that README for the
per-figure breakdown and how to regenerate each plot.

---

## License

This project is released under the [MIT License](LICENSE). Note that the
external dependencies keep their own licences (e.g. the CommonOcean Drivability
Checker is BSD-licensed by TU Munich, and the Waymo Open Motion Dataset is
subject to its own licence agreement).

---

## Acknowledgements

This codebase builds on ideas and components from
[CommonOcean / CommonRoad Drivability Checker](https://commonocean.cps.cit.tum.de/commonocean-dc)
(TU Munich) for trajectory feasibility checking. The open-loop predictor and the
differentiable planner follow the structure of
[DIPP](https://github.com/MCZhi/DIPP) (Huang et al., IEEE TNNLS 2023). The
benchmarks use [GameFormer](https://github.com/MCZhi/GameFormer) (Huang et al.,
ICCV 2023) and the [Argoverse 2](https://www.argoverse.org/av2.html) Motion
Forecasting dataset. Please cite the respective works if you use these
components.
