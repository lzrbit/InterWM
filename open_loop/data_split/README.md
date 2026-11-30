# WOMD samples used by the open-loop model

Which Waymo Open Motion Dataset samples were used to train and validate
`../checkpoints/interwm_openloop.pth`, taken from the split files written by the
training run (`selected_files_{train,val}.txt`).

## Files

| File | Rows | Content |
|---|---|---|
| `clips.csv.gz` | 714,404 | one row per clip: `scenario_id`, `t` (current step, 0.1 s), `split` (`train` / `val`), `pedestrian`, `cyclist` (1 if one is among the 10 agents nearest to the ego at `t`) |
| `scenarios.csv.gz` | 70,317 | all scenarios of the `training_20s` shards used: `scenario_id`, `shard`, `num_steps` |
| `split_stats.py` | | prints the tables below from the two files (pandas only) |
| `export_split.py` | | rebuilds the two files from a training log folder and the raw shards (TensorFlow, waymo-open-dataset) |

The processed file of a clip is `u_ego_<scenario_id>_<t>.npz`. The scene-disjoint
test sets of the benchmarks are in [`scene_disjoint/`](scene_disjoint).

## Sample selection

- Source: WOMD `training_20s` (20 s scenarios at 10 Hz). The shards 00004, 00006
  and 00007 of the 1,000 were not used; every scenario of the training run is in
  the remaining 997 shards.
- Clips: 2 s history and 5 s future, current step `t = 20, 30, ...` with `t + 50 < T`
  (stride 1 s), i.e. 13 candidates per 199-step scenario
  (`data_process_step_1.py`).
- A candidate is kept if a reference route of the ego can be extracted (step 1)
  and the ego trajectory is dynamically feasible with a reconstructed control
  sequence (`data_process_step_2.py`, CommonOcean feasibility checker).
- Split: the kept clips are shuffled (seed 42) and split 90 / 10 into training and
  validation. The split is at clip level, so most validation scenarios also
  contribute other clips to the training set. The validation set is the one used
  for the open-loop metrics of `../README.md`; there is no separate clip-level test
  set. The benchmarks use scene-disjoint test sets instead (last two rows of the
  split table).
- Neighbours: the 10 agents nearest to the ego at `t` (all types).

## Statistics

Output of `python split_stats.py`:

### Samples

|  | available | used (train + val) |
|---|---|---|
| training_20s shards | 997 | 997 |
| scenarios | 70,317 | 68,311 |
| candidate clips (2 s history + 5 s future, stride 1 s) | 914,050 | 714,404 |

Clips kept after route extraction (step 1) and the feasibility filter (step 2): 78.2 % of the candidates.

### Split

| set | clips | % clips | scenarios | scenarios shared with train | pedestrian % | cyclist % | pedestrian or cyclist % |
|---|---|---|---|---|---|---|---|
| train | 642,963 | 90.0 | 68,195 | - | 34.4 | 10.8 | 40.7 |
| validation | 71,441 | 10.0 | 43,503 | 43,387 (99.7 %) | 34.3 | 10.9 | 40.7 |
| scene-disjoint test (main) | 134 | - | 116 | 0 | 30.6 | 4.5 | 32.8 |
| scene-disjoint test (pool) | - | - | 2,122 | 0 | - | - | - |

### Clips per current time in the 20 s scenario

| t (s) | train | validation |
|---|---|---|
| 2 | 51,596 | 5,844 |
| 3 | 51,019 | 5,568 |
| 4 | 50,428 | 5,644 |
| 5 | 49,804 | 5,598 |
| 6 | 49,258 | 5,405 |
| 7 | 48,691 | 5,496 |
| 8 | 48,484 | 5,352 |
| 9 | 48,396 | 5,315 |
| 10 | 48,647 | 5,295 |
| 11 | 48,935 | 5,404 |
| 12 | 49,195 | 5,474 |
| 13 | 49,196 | 5,519 |
| 14 | 49,314 | 5,527 |

Clips per used scenario: mean 10.46, median 13, min 1, max 13.


The main scene-disjoint test set holds the 116 scenarios that occur only in the
validation split and pass the filters (134 clips). The pool is the full set of 2,122
scenarios held out from the training sets of both models; 2,106 of them yield at
least one evaluated frame (27,345 frames).

## Reproducing the split

Train on exactly these clips:

```bash
python -m open_loop.train --name openloop --train_set ./data/waymo_processed_step_2 \
    --split_file open_loop/data_split/clips.csv.gz
```

Without `--split_file`, `train.py` draws a new 90 / 10 split (seed 42) over the
processed files found on disk; its order depends on the file system. To export the
split of a new run:

```bash
python open_loop/data_split/export_split.py --log_dir training_log/openloop \
    --tfrecords ./data/training_20s --out <folder>
```
