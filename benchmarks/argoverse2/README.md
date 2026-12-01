# Cross-dataset cases on Argoverse 2

Zero-shot application of InterWM (`open_loop/checkpoints/interwm_openloop.pth`, trained on WOMD only)
to the Argoverse 2 Motion Forecasting validation split. Model, weights and evaluation code are
unchanged; GameFormer (trained on WOMD) is run on the same frames as a
reference. This folder contains the conversion of Argoverse 2 scenarios to the WOMD format, the
list of the test scenarios and representative frames as case files and figures (Supplementary
Fig. S24 of the paper). The quantitative cross-dataset results are reported in the paper
(Supplementary Sec. 18.3, Table S23).

## Data

- 1,000 scenarios of the AV2 Motion Forecasting validation split (`splits/scenario_ids_av2_val_1000.txt`).
- `av2_to_waymo.py` converts them to WOMD `scenario_pb2.Scenario` TFRecords (all 1,000 converted,
  `splits/converted_scenarios.tsv`). Both datasets are sampled at 10 Hz; AV2 scenarios are 11 s long,
  so each contributes up to four 7 s clips (`t = 2, 3, 4, 5 s`).
- Approximations made by the conversion: AV2 provides no box sizes (class defaults are used), no
  speed limits (30 mph) and no traffic-light or stop-sign states; lane geometry is resampled to
  0.5 m and drivable-area outlines are used as road edges. Static and unknown objects are dropped.

## Cases

Scene files in `cases/` (same format as `../gameformer/cases`). Plan ADE / prediction ADE (m):

| Case | InterWM | GameFormer |
|---|---|---|
| `AV2_GameFormer_collision_03ea387c-b884-43e0-a6b4-071120cd08a2_t50` | **0.98** / **0.44** | 2.44 / 0.73 (collision) |
| `AV2_GameFormer_collision_06721e94-d280-4059-af2b-5acfee25c963_t40` | **1.15** / **0.73** | 2.93 / 1.93 (collision) |
| `AV2_GameFormer_collision_07f76766-cfd3-41bf-bb9f-f3bc6e1658cc_t30` | **0.88** / **0.47** | 1.62 / 0.73 (collision) |
| `AV2_GameFormer_off_route_03b8e752-e33e-46a0-a2c4-98e2ffe60edd_t30` | **0.96** / **1.09** | 2.04 / 1.71 (off-route) |
| `AV2_InterWM_better_00351569-255c-433e-b97b-e2a844d1b6e0_t50` | **0.55** / **0.46** | 1.19 / 1.03 |
| `AV2_InterWM_better_053c3bcc-4786-4058-b1e3-465be3de0ab7_t20` | **0.57** / 1.82 | 3.25 / **1.72** |
| `AV2_InterWM_better_06dd6a02-555f-4f24-87de-af0e692e8788_t40` | **0.35** / 1.00 | 4.14 / **0.99** |
| `AV2_InterWM_better_08494ea7-00df-48bb-be1d-7a19518b76df_t50` | **0.89** / **0.61** | 2.76 / 0.65 |
| `AV2_InterWM_better_08903b30-d4ff-4173-bf5f-9ad22eac521d_t50` | **0.72** / **0.13** | 3.86 / 0.18 |
| `AV2_InterWM_better_09dbb9bd-2689-4a23-a0ac-74165d7b911f_t50` | **0.77** / **0.18** | 1.68 / 0.48 |

Selected with the same criteria as the WOMD cases (see `../gameformer/README.md`; 101 of the 3,984
frames qualify). In all ten scenes the InterWM plan stays close to the human driver; the GameFormer
plan collides, leaves the route or runs far beyond the human trajectory. Figures: `figures/<case>.png`.

![case](figures/AV2_InterWM_better_06dd6a02-555f-4f24-87de-af0e692e8788_t40.png)

## Reproduction

```bash
# figures from the released case files (numpy + matplotlib)
python ../plot_cases.py

# conversion of Argoverse 2 scenarios to the WOMD format (pyarrow, tensorflow, waymo-open-dataset)
python av2_to_waymo.py --src <av2>/motion-forecasting/val --dst data/av2_womd \
    --ids splits/scenario_ids_av2_val_1000.txt
```
