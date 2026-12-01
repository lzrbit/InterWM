# InterWM and GameFormer on WOMD

Cases of InterWM and GameFormer on WOMD scenes that are disjoint from the training set, the run time of
GameFormer's level-k game decoder, and the preprocessing that builds the GameFormer training samples with
the temporal settings of InterWM (`preprocess_gameformer.py`). The quantitative comparison is reported in
the paper (Supplementary Sec. 14, Tables S13–S15).

## Cases

Scene files in `cases/` contain the map, all agents, both plans, all neighbour predictions and the
frame metrics in the ego frame (origin at the ego centre, x along the ego heading). Plan ADE /
prediction ADE (m):

| Case | InterWM | GameFormer |
|---|---|---|
| `Waymo_GameFormer_collision_147d644f37ec0914_t110` ¹ | **0.70** / **0.70** | 1.79 / 1.69 (collision) |
| `Waymo_GameFormer_collision_6c03e740899af928_t120` | **0.92** / **0.13** | 1.84 / 0.15 (collision) |
| `Waymo_GameFormer_collision_80ee3f117f727d9b_t120` | **0.73** / 0.49 | 1.72 / 0.49 (collision) |
| `Waymo_GameFormer_collision_9f13aad050ea6ff3_t110` | **0.64** / **0.08** | 2.09 / 0.27 (collision) |
| `Waymo_GameFormer_off_route_3a48fd4b8ea2f649_t100` | **0.84** / **0.24** | 2.53 / 0.30 (off-route) |
| `Waymo_GameFormer_off_route_8617e8b85844d9cd_t110` | **0.69** / 0.28 | 1.99 / 0.28 (off-route) |
| `Waymo_InterWM_better_52417b7993de628b_t60` | **0.49** / **0.02** | 1.09 / 0.21 |
| `Waymo_InterWM_better_8414ca1eba6b43da_t110` | **0.55** / **0.43** | 1.70 / 0.85 |
| `Waymo_InterWM_better_984fe7fbe0d6fd2f_t20` | **0.44** / **0.84** | 1.63 / 2.50 |
| `Waymo_both_good_6702134c9d7db77_t140` | **0.34** / **0.52** | 0.43 / 0.74 |

¹ one of the 116 held-out scenarios of the main split that contribute no clip to training
(`../../open_loop/data_split/scene_disjoint/scene_ids_main_116.txt`); the other scenes are from the rest of the
scenario-disjoint pool (`scene_ids_pool_2122.txt`). Candidates were ranked by these criteria (InterWM plan ADE < 1.5 m without collision, off-route or red-light
violation, lateral zig-zag of the plan < 5 cm, human driver travelling more than 15 m in 5 s; 315 of
the 27,345 frames qualify), one frame per scenario, and picked after inspecting the rendered scenes.
Figures: `figures/<case>.png`.

![case](figures/Waymo_InterWM_better_984fe7fbe0d6fd2f_t20.png)

## Run time

`results/latency_{gpu,cpu}.json` hold the inference time of GameFormer against the number of level-k
reasoning levels and of interacting agents, with InterWM as reference;
`figures/latency_gameformer_vs_interwm.{pdf,png}`.

## Reproduction

```bash
python plot.py            # case figures and the run-time figure (numpy + matplotlib)
python ../plot_cases.py   # all cases of both benchmarks
```
