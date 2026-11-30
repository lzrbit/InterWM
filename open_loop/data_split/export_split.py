"""Build clips.csv.gz and scenarios.csv.gz from a training run and the raw WOMD scenarios.

The training script records the file split in training_log/<name>/selected_files_{train,val}.txt
(one processed file u_ego_<scenario_id>_<t>.npz per line). This script turns those lists into
clip ids, indexes the raw training_20s shards and marks, for every clip, whether a pedestrian or a
cyclist is among the 10 agents nearest to the ego at the current step (the neighbour selection of
data_process_step_1.py). Requires tensorflow and waymo-open-dataset.

python export_split.py --log_dir training_log/openloop --tfrecords ./data/training_20s --procs 8
"""
import os
import re
import glob
import argparse
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import pandas as pd

NUM_NEIGHBORS = 10
PEDESTRIAN, CYCLIST = 2, 3
GZIP = {'method': 'gzip', 'mtime': 0}


def read_split(log_dir):
    rows = []
    for split in ('train', 'val'):
        with open(os.path.join(log_dir, f'selected_files_{split}.txt')) as f:
            for line in f:
                m = re.search(r'u_ego_([0-9a-f]+)_(\d+)\.npz', line)
                if m:
                    rows.append((m.group(1), int(m.group(2)), split))
    return pd.DataFrame(rows, columns=['scenario_id', 't', 'split'])


def scan_shard(job):
    path, wanted = job
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    from waymo_open_dataset.protos import scenario_pb2

    scenarios, flags = [], []
    for record in tf.data.TFRecordDataset(path):
        scenario = scenario_pb2.Scenario()
        scenario.ParseFromString(record.numpy())
        sid = scenario.scenario_id
        scenarios.append((sid, os.path.basename(path), len(scenario.timestamps_seconds)))
        sdc = scenario.sdc_track_index
        for t in wanted.get(sid, ()):
            ego = scenario.tracks[sdc].states[t]
            neighbours = sorted((np.hypot(tr.states[t].center_x - ego.center_x, tr.states[t].center_y - ego.center_y),
                                 tr.object_type)
                                for i, tr in enumerate(scenario.tracks) if i != sdc and tr.states[t].valid)
            types = {k for _, k in neighbours[:NUM_NEIGHBORS]}
            flags.append((sid, t, int(PEDESTRIAN in types), int(CYCLIST in types)))
    return scenarios, flags


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--log_dir', required=True, help='folder with selected_files_{train,val}.txt')
    parser.add_argument('--tfrecords', required=True, help='folder with the training_20s shards')
    parser.add_argument('--out', default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument('--procs', type=int, default=4)
    args = parser.parse_args()

    clips = read_split(args.log_dir)
    wanted = defaultdict(list)
    for sid, t in zip(clips.scenario_id, clips.t):
        wanted[sid].append(t)
    files = sorted(glob.glob(os.path.join(args.tfrecords, '*tfrecord*')))

    scenarios, flags = [], []
    with Pool(args.procs) as pool:
        for k, (s, f) in enumerate(pool.imap_unordered(scan_shard, [(p, wanted) for p in files])):
            scenarios += s
            flags += f
            print(f'[{k + 1}/{len(files)}]', flush=True)

    scenarios = pd.DataFrame(scenarios, columns=['scenario_id', 'shard', 'num_steps']).sort_values('scenario_id')
    flags = pd.DataFrame(flags, columns=['scenario_id', 't', 'pedestrian', 'cyclist'])
    clips = clips.merge(flags, on=['scenario_id', 't'], how='left')
    missing = clips.pedestrian.isna().sum()
    if missing:
        print(f'warning: {missing} clips belong to scenarios not found in {args.tfrecords}')
    clips = clips.dropna().astype({'pedestrian': int, 'cyclist': int}).sort_values(['scenario_id', 't'])
    clips.to_csv(os.path.join(args.out, 'clips.csv.gz'), index=False, compression=GZIP)
    scenarios.to_csv(os.path.join(args.out, 'scenarios.csv.gz'), index=False, compression=GZIP)
    print(f'{len(clips):,} clips, {len(scenarios):,} scenarios')


if __name__ == '__main__':
    main()
