# Field-test trajectories

Recorded trajectories of the 30 valid digital-twin field tests (Supplementary Sec. 8 and 19 of the
paper): at an unsignalised intersection of a closed test field, the automated vehicle (AV) running
the InterWM planner interacts with a real background vehicle (BV) driven by a recruited driver and
with one digital BV simulated by the intelligent driver model. The digital BV exists only in the
digital twin and is not part of these files.

## Files

| File | Content |
|---|---|
| `trajectories/run_<nn>.csv` | one test run, 10 Hz (columns below) |
| `runs.csv` | recording time (local), number of frames, duration and minimum distance of every run |
| `plot.py` | draws all runs and the speeds and distance of each run (`numpy`, `matplotlib`) |
| `figures/` | output of `plot.py` |

Columns of `run_<nn>.csv`:

| Column | Unit | Meaning |
|---|---|---|
| `t_s` | s | time since the start of the run |
| `av_x_m`, `av_y_m` | m | position of the AV |
| `bv_x_m`, `bv_y_m` | m | position of the human-driven BV |
| `av_speed_mps`, `bv_speed_mps` | m/s | speed, finite differences of the positions (unfiltered) |
| `distance_m` | m | distance between the two vehicles |

Positions come from the RTK-GPS receivers of the two vehicles, synchronised to 10 Hz, projected
to UTM zone 51N and shifted to a local origin shared by all runs (x east, y north). Absolute
coordinates are not released. The speeds are unfiltered and show the quantisation of the GPS
fixes; smooth them before computing accelerations.

The kinematic statistics of the field tests shown in the paper (Fig. 8c, 8d) are regenerated
from their own data in [`../paper_results/Fig_8`](../paper_results/README.md).

## Reproduction

```bash
python field_test/plot.py              # all runs
python field_test/plot.py --runs 1 7   # selected runs
```

![all runs](figures/trajectories_all.png)
