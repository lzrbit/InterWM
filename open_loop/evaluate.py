import os
import re
import glob
import argparse
import logging

import numpy as np
import pandas as pd
import torch
import tensorflow as tf
import matplotlib as mpl
import matplotlib.pyplot as plt
from tqdm import tqdm

from utils.train_utils import init_logging
from utils.test_utils import (TestDataProcess, check_collision, check_traffic, check_dynamics,
                              check_similarity, check_prediction, map_process, traffic_signal_process, transform)
from .planning_utils import bicycle_model, select_future
from .model.predictor import Predictor
from waymo_open_dataset.protos import scenario_pb2


def render_frame(parsed_data, processor, timestep, sdc_id, neighbor_ids, plan, prediction, gt_data, save_name=None):
    plt.ion()

    # map
    for vector in parsed_data.map_features:
        vector_type = vector.WhichOneof("feature_data")
        vector = getattr(vector, vector_type)
        map_process(vector, vector_type)

    # sdc
    agent_color = ['r', 'm', 'b', 'g']  # [sdc, vehicle, pedestrian, cyclist]
    color = agent_color[0]
    track = parsed_data.tracks[sdc_id].states[timestep]
    curr_state = (track.center_x, track.center_y, track.heading)
    plan = transform(plan, curr_state, include_curr=True)

    rect = plt.Rectangle((track.center_x-track.length/2, track.center_y-track.width/2),
                         track.length, track.width, linewidth=1, color=color, alpha=0.6, zorder=3,
                         transform=mpl.transforms.Affine2D().rotate_around(*(track.center_x, track.center_y), track.heading) + plt.gca().transData)
    plt.gca().add_patch(rect)
    plt.plot(plan[::5, 0], plan[::5, 1], linewidth=1, color=color, marker='.', markersize=1, zorder=4)
    ego_gt = np.insert(gt_data[0, :, :3], 0, curr_state, axis=0)
    plt.plot(ego_gt[:, 0], ego_gt[:, 1], 'k--', linewidth=1, zorder=4)

    # neighbors
    for i, id in enumerate(neighbor_ids):
        track = parsed_data.tracks[id].states[timestep]
        color = agent_color[parsed_data.tracks[id].object_type]
        rect = plt.Rectangle((track.center_x-track.length/2, track.center_y-track.width/2),
                             track.length, track.width, linewidth=1, color=color, alpha=0.6, zorder=3,
                             transform=mpl.transforms.Affine2D().rotate_around(*(track.center_x, track.center_y), track.heading) + plt.gca().transData)
        plt.gca().add_patch(rect)
        predict_traj = transform(prediction[i], curr_state)
        predict_traj = np.insert(predict_traj, 0, (track.center_x, track.center_y), axis=0)
        plt.plot(predict_traj[::5, 0], predict_traj[::5, 1], linewidth=1, color=color, marker='.', markersize=1, zorder=3)

        other_gt = np.insert(gt_data[i+1, :, :3], 0, (track.center_x, track.center_y, track.heading), axis=0)
        other_gt = other_gt[other_gt[:, 0] != 0]
        plt.plot(other_gt[:, 0], other_gt[:, 1], 'k--', linewidth=1, zorder=3)

    # other agents
    for i, track in enumerate(parsed_data.tracks):
        state = track.states[timestep]
        if i not in [sdc_id] + neighbor_ids and state.valid:
            rect = plt.Rectangle((state.center_x-state.length/2, state.center_y-state.width/2),
                                 state.length, state.width, linewidth=1, color='k', alpha=0.6, zorder=3,
                                 transform=mpl.transforms.Affine2D().rotate_around(*(state.center_x, state.center_y), state.heading) + plt.gca().transData)
            plt.gca().add_patch(rect)

    # traffic lights
    for signal in parsed_data.dynamic_map_states[timestep].lane_states:
        traffic_signal_process(processor.lanes, signal)

    plt.gca().axis([-100 + plan[0, 0], 100 + plan[0, 0], -100 + plan[0, 1], 100 + plan[0, 1]])
    plt.gca().set_facecolor('xkcd:grey')
    plt.gca().margins(0)
    plt.gca().set_aspect('equal')
    plt.gca().axes.get_yaxis().set_visible(False)
    plt.gca().axes.get_xaxis().set_visible(False)
    plt.tight_layout()

    if save_name is not None:
        plt.savefig(save_name)

    plt.pause(0.01)
    plt.clf()


def open_loop_eval():
    # logging
    log_path = f"./testing_log/{args.name}/"
    os.makedirs(log_path, exist_ok=True)
    init_logging(log_file=log_path + 'test.log')

    logging.info("------------- {} -------------".format(args.name))
    logging.info("Use device: {}".format(args.device))

    # test files: a directory of tfrecord shards or a single shard
    if os.path.isfile(args.test_set):
        files = [args.test_set]
    else:
        files = sorted(glob.glob(os.path.join(args.test_set, '*')))
    processor = TestDataProcess()

    # cached results
    results = {key: [] for key in ['scenario_id', 'timestep', 'collision', 'red_light', 'off_route',
                                   'Acc', 'Jerk', 'Lat_Acc', 'Human_Acc', 'Human_Jerk', 'Human_Lat_Acc',
                                   'Prediction_ADE', 'Prediction_FDE', 'Human_L2_1s', 'Human_L2_3s', 'Human_L2_5s']}

    # load model
    predictor = Predictor(50).to(args.device)
    predictor.load_state_dict(torch.load(args.model_path, map_location=args.device))
    predictor.eval()

    num_scenarios = 0
    for file in tqdm(files, desc="Processing files", unit="file", dynamic_ncols=True):
        match = re.search(r'-(\d{5})-of', file)
        index = match.group(1) if match else os.path.basename(file)
        scenarios = tf.data.TFRecordDataset(file)

        for scenario in scenarios:
            if args.max_scenarios is not None and num_scenarios >= args.max_scenarios:
                break
            num_scenarios += 1

            parsed_data = scenario_pb2.Scenario()
            parsed_data.ParseFromString(scenario.numpy())

            scenario_id = parsed_data.scenario_id
            sdc_id = parsed_data.sdc_track_index
            timesteps = parsed_data.timestamps_seconds

            # build map
            processor.build_map(parsed_data.map_features, parsed_data.dynamic_map_states)

            # one test frame every 1 s
            for timestep in range(20, len(timesteps)-50, 10):
                try:
                    logging.info(f"Scenario: {scenario_id} Time: {timestep}")
                    input_data = processor.process_frame(timestep, sdc_id, parsed_data.tracks)
                    ego = torch.from_numpy(input_data[0]).to(args.device)
                    neighbors = torch.from_numpy(input_data[1]).to(args.device)
                    lanes = torch.from_numpy(input_data[2]).to(args.device)
                    crosswalks = torch.from_numpy(input_data[3]).to(args.device)
                    ref_line = torch.from_numpy(input_data[4]).to(args.device)
                    neighbor_ids, norm_gt_data, gt_data = input_data[5], input_data[6], input_data[7]
                    current_state = torch.cat([ego.unsqueeze(1), neighbors[..., :-1]], dim=1)[:, :, -1]
                except Exception as e:
                    logging.error(f"Error at timestep {timestep} in scenario {scenario_id}: {e}")
                    continue

                # predict and take the highest-scored mode
                with torch.no_grad():
                    plans, predictions, scores, cost_function_weights = predictor(ego, neighbors, lanes, crosswalks)
                    plan, prediction = select_future(plans, predictions, scores)

                plan = bicycle_model(plan, ego[:, -1], use_tan=True)[:, :, :3]
                plan = plan.cpu().numpy()[0]
                prediction = prediction.cpu().numpy()[0]

                # metrics
                collision = check_collision(plan, norm_gt_data[1:], current_state.cpu().numpy()[0, :, 5:])
                traffic = check_traffic(plan, ref_line.cpu().numpy()[0])
                acc, jerk, lat_acc = check_dynamics(plan)
                human_acc, human_jerk, human_lat_acc = check_dynamics(norm_gt_data[0])
                similarity = check_similarity(plan, norm_gt_data[0])
                prediction_error = check_prediction(prediction, norm_gt_data[1:])

                logging.info(f"Collision: {collision}, Red light: {traffic[0]}, Off route: {traffic[1]}")
                logging.info(f"Acceleration: {acc}, Jerk: {jerk}, Lateral_Acceleration: {lat_acc}")
                logging.info(f"Human: Acceleration: {human_acc}, Jerk: {human_jerk}, Lateral_Acceleration: {human_lat_acc}")
                logging.info(f"Similarity@1s: {similarity[9]}, Similarity@3s: {similarity[29]}, Similarity@5s: {similarity[49]}")
                logging.info(f"Prediction ADE: {prediction_error[0]}, FDE: {prediction_error[1]}")

                for key, value in zip(results.keys(),
                                      [scenario_id, timestep, collision, traffic[0], traffic[1],
                                       acc, jerk, lat_acc, human_acc, human_jerk, human_lat_acc,
                                       prediction_error[0], prediction_error[1],
                                       similarity[9], similarity[29], similarity[49]]):
                    results[key].append(value)

                if args.render:
                    save_name = None
                    if args.save:
                        save_path = os.path.join(log_path, 'images')
                        os.makedirs(save_path, exist_ok=True)
                        save_name = f'{save_path}/{index}_{scenario_id}_{timestep}.png'
                    render_frame(parsed_data, processor, timestep, sdc_id, neighbor_ids, plan, prediction, gt_data, save_name)

    # save results
    df = pd.DataFrame(data=results)
    df.to_csv(os.path.join(log_path, 'testing_log_final.csv'))
    logging.info(f"Evaluated {len(df)} frames from {num_scenarios} scenarios")
    logging.info(df.drop(columns=['scenario_id', 'timestep']).astype(float).mean().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Open-loop evaluation of the predictor and planner')
    parser.add_argument('--name', type=str, help='log name', default="openloop_test")
    parser.add_argument('--test_set', type=str, help='directory of raw Waymo tfrecord shards, or a single shard',
                        default='./data/training_20s')
    parser.add_argument('--model_path', type=str, help='path to the model weights', default='open_loop/checkpoints/interwm_openloop.pth')
    parser.add_argument('--max_scenarios', type=int, help='stop after this many scenarios', default=None)
    parser.add_argument('--render', action="store_true", help='render the scenario', default=False)
    parser.add_argument('--save', action="store_true", help='save the rendered images', default=False)
    parser.add_argument('--device', type=str, help='run on which device', default='cpu')
    args = parser.parse_args()

    open_loop_eval()
