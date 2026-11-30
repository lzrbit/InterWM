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

| Case | Scenario and frame | InterWM | GameFormer |
|---|---|---|---|
| `AV2_case_1` | `06dd6a02-555f-4f24-87de-af0e692e8788`, t = 4 s | **0.35** / 1.00 | 4.14 / **0.99** |
| `AV2_case_2` | `08494ea7-00df-48bb-be1d-7a19518b76df`, t = 5 s | **0.89 / 0.61** | 2.76 / 0.65 |
| `AV2_case_3` | `08903b30-d4ff-4173-bf5f-9ad22eac521d`, t = 5 s | **0.72 / 0.13** | 3.86 / 0.18 |

In all three scenes the InterWM plan stays close to the human driver, while the GameFormer plan runs far beyond the
human trajectory (cases 1 and 3) or turns into the side street (case 2).

![case](figures/AV2_case_1.png)

## Reproduction

```bash
# figures from the released case files (numpy + matplotlib)
python ../plot_cases.py

# conversion of Argoverse 2 scenarios to the WOMD format (pyarrow, tensorflow, waymo-open-dataset)
python av2_to_waymo.py --src <av2>/motion-forecasting/val --dst data/av2_womd \
    --ids splits/scenario_ids_av2_val_1000.txt
```
