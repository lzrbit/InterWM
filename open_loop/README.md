# Open-loop predictor and planner

Joint ego planner / neighbour predictor used for the open-loop benchmarks
([`../benchmarks`](../benchmarks/README.md)). It follows the structure of
[DIPP](https://github.com/MCZhi/DIPP) and is trained end-to-end with a
differentiable Gauss-Newton planner. The data processing and the evaluation
metrics are shared with the main pipeline (`data_process_step_*.py`,
`utils/`).

| File | Content |
| --- | --- |
| `model/predictor.py` | network (`Predictor`) |
| `model/planner.py` | differentiable planner (`MotionPlanner`, requires [Theseus](https://github.com/facebookresearch/theseus)) |
| `planning_utils.py` | kinematic roll-out, mode selection, losses and metrics |
| `train.py` | training |
| `evaluate.py` | open-loop evaluation on raw Waymo scenarios |
| `checkpoints/interwm_openloop.pth` | released weights |
| `data_split/` | WOMD samples used for training and validation, with statistics |

All commands are run from the repository root.

## Weights: `checkpoints/interwm_openloop.pth`

Weights of the open-loop predictor and planner (`model/predictor.py`, class
`Predictor`) used for the open-loop benchmarks in the paper. The network
encodes the ego, up to 10 neighbours and their local maps, and outputs three
joint modes, each with an ego control sequence (acceleration, steering) and
neighbour trajectories over a 5 s horizon (50 steps at 0.1 s), together with
mode scores and the planner cost weights.

- File: PyTorch `state_dict`, 7.74 M parameters, 31 MB
- SHA-256: `e90539fe08fa985684d5447558d2549a9f20b95b9b997f006395cd98feefa08b`

### Training configuration

Trained with `train.py` using its default arguments (training requires
`pip install theseus-ai`; evaluation does not):

| Setting | Value |
| --- | --- |
| Data | Waymo Open Motion Dataset `training_20s`, processed with `data_process_step_1.py` / `data_process_step_2.py` |
| Split | 90 / 10 random clip split, seed 42 (642,963 train / 71,441 validation clips from 68,311 scenarios); listed in [`data_split/`](data_split/README.md) |
| Batch size | 64 |
| Optimizer | Adam, learning rate 2e-4 |
| Schedule | StepLR, step 4 epochs, gamma 0.5 |
| Epochs | 20 (first 4 without the planner; the differentiable planner is added from the fifth epoch) |
| Gradient clipping | 5.0 |

```bash
python -m open_loop.train --name openloop --train_set ./data/waymo_processed_step_2 \
    --split_file open_loop/data_split/clips.csv.gz
```

### Loading

```python
import torch
from open_loop.model import Predictor

predictor = Predictor(50)
predictor.load_state_dict(torch.load('open_loop/checkpoints/interwm_openloop.pth', map_location='cpu'))
predictor.eval()
```

## Evaluation

```bash
python -m open_loop.evaluate \
    --name openloop_test \
    --test_set ./data/training_20s \
    --device cpu
```

One frame every 1 s is evaluated with the highest-scored mode. Per-frame
collision, red-light and off-route flags, acceleration / jerk / lateral
acceleration, prediction ADE / FDE and the L2 distance to the human trajectory
at 1 / 3 / 5 s are written to `testing_log/{name}/testing_log_final.csv`; add
`--render --save` to save rendered frames.
