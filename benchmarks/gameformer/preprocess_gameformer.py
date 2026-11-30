"""Build GameFormer open-loop training samples with the same temporal settings as InterWM.

Uses the official GameFormer data processor (MCZhi/GameFormer, open_loop_planning/data_process.py) and
changes only:
  * hist_len 11 -> 20 (2 s history, as InterWM);
  * sampled timesteps range(20, T - 50, 10), as in open_loop/evaluate.py;
  * scenarios listed in --exclude (the test pool,
    ../../open_loop/data_split/scene_disjoint/scene_ids_pool_2122.txt) are skipped.

python preprocess_gameformer.py --gameformer_root <GameFormer> --files <txt list of tfrecords> \
    --save_path <out dir> \
    --exclude ../../open_loop/data_split/scene_disjoint/scene_ids_pool_2122.txt
"""
import os
import sys
import argparse
from multiprocessing import Pool

import numpy as np
import tensorflow as tf
from waymo_open_dataset.protos import scenario_pb2

tf.config.set_visible_devices([], 'GPU')

HIST_LEN = 20
EXCLUDE = set()
SAVE_PATH = None


def process_file(data_file):
    from data_process import DataProcess
    proc = DataProcess([data_file])
    proc.hist_len = HIST_LEN
    n = 0
    for record in tf.data.TFRecordDataset(data_file):
        scenario = scenario_pb2.Scenario()
        scenario.ParseFromString(record.numpy())
        sid = scenario.scenario_id
        if sid in EXCLUDE:
            continue
        sdc = scenario.sdc_track_index
        horizon = len(scenario.tracks[sdc].states)
        proc.build_map(scenario.map_features, scenario.dynamic_map_states)
        for t in range(20, horizon - proc.future_len, 10):
            out = os.path.join(SAVE_PATH, f'{sid}_{t}.npz')
            if os.path.exists(out):
                continue
            try:
                ego = proc.ego_process(sdc, t, scenario.tracks)
                ref = proc.route_process(sdc, t, proc.current_xyh, scenario.tracks)
                if ref is None:
                    continue
                neighbors, _ = proc.neighbors_process(sdc, t, scenario.tracks)
                lanes = np.zeros((proc.num_neighbors + 1, proc.n_lanes, 100, 16), np.float32)
                crosswalks = np.zeros((proc.num_neighbors + 1, proc.n_crosswalks, 100, 3), np.float32)
                lanes[0], crosswalks[0] = proc.map_process(ego, t, type=1)
                for i in range(proc.num_neighbors):
                    if neighbors[i, -1, 0] != 0:
                        lanes[i + 1], crosswalks[i + 1] = proc.map_process(neighbors[i], t)
                gt = proc.ground_truth_process(sdc, t, scenario.tracks)
                ego, neighbors, lanes, crosswalks, ref, gt = proc.normalize_data(
                    ego, neighbors, lanes, crosswalks, ref, gt, viz=False)
                np.savez(out, ego=ego, neighbors=neighbors, map_lanes=lanes, map_crosswalks=crosswalks,
                         ref_line=ref, gt_future_states=gt)
                n += 1
            except Exception as e:
                print(f'skip {sid}_{t}: {e}', flush=True)
    return os.path.basename(data_file), n


def init_worker(root, exclude, save_path):
    global EXCLUDE, SAVE_PATH
    sys.path[:0] = [root, os.path.join(root, 'open_loop_planning')]
    EXCLUDE, SAVE_PATH = exclude, save_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gameformer_root', required=True, help='clone of MCZhi/GameFormer')
    parser.add_argument('--files', required=True, help='text file with one tfrecord path per line')
    parser.add_argument('--save_path', required=True)
    parser.add_argument('--exclude', default=None, help='text file with scenario ids to skip')
    parser.add_argument('--procs', type=int, default=8)
    args = parser.parse_args()

    os.makedirs(args.save_path, exist_ok=True)
    exclude = set(open(args.exclude).read().split()) if args.exclude else set()
    files = [line.strip() for line in open(args.files) if line.strip()]
    total = 0
    with Pool(args.procs, initializer=init_worker,
              initargs=(os.path.abspath(args.gameformer_root), exclude, args.save_path)) as pool:
        for k, (name, n) in enumerate(pool.imap_unordered(process_file, files)):
            total += n
            print(f'[{k + 1}/{len(files)}] {name}: {n} samples (total {total})', flush=True)


if __name__ == '__main__':
    main()
