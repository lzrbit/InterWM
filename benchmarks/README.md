# Benchmarks

| Folder | Content |
|---|---|
| [`gameformer/`](gameformer/README.md) | Ten cases of InterWM and GameFormer on WOMD scenes that are disjoint from the training set, and the run time of the level-k game decoder: `python gameformer/plot.py`. `preprocess_gameformer.py` builds the GameFormer training samples with the temporal settings of InterWM |
| [`argoverse2/`](argoverse2/README.md) | Ten zero-shot cases of InterWM on Argoverse 2 (converted to the WOMD scenario format) |
| `plot_cases.py` | Draws every released case: `python plot_cases.py` |

All figures are regenerated from the released case and latency files with `numpy` and `matplotlib`.

Case files (`*/cases/*.json`) store one frame each: the vector map within 100 m, all agents with
their 2 s history and 5 s future, both models' plans and neighbour predictions, and the frame
metrics, in the ego frame (origin at the ego centre, x along the ego heading, metres).
