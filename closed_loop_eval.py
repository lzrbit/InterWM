import os
import glob
import argparse
import logging

import numpy as np
import torch
import tensorflow as tf

from utils.plot_utils import *
from utils.simulator import *
from utils.test_utils import *
from utils.train_utils import *
from waymo_open_dataset.protos import scenario_pb2
from feasibility_utils import reconstruct_ego_control

# the InterWM world model and its MPC planner are used only through planner_api
from planner_api import load_predictor, query_world_model, plan_step, PREDICTION_HORIZON

SIMULATION_DURATION = 20


def closed_loop_eval():
    # logging
    log_path = f"./testing_log/{args.name}/"
    os.makedirs(log_path, exist_ok=True)
    init_logging(log_file=log_path + 'test.log')

    logging.info("------------- {} -------------".format(args.name))
    logging.info("Use device: {}".format(args.device))

    # test file
    files = glob.glob(args.test_set + '/*')
    processor = TestDataProcess()

    # set up simulator
    simulator = Simulator(SIMULATION_DURATION)

    # load model
    predictor = load_predictor(args, args.model_path, PREDICTION_HORIZON)




    # iterate test files
    for file in files:
        split_file = file.split('/')
        file_name = split_file[-1]
        print(file_name)
        video_path = f"./testing_log/{args.name}/{file_name}/"
        os.makedirs(video_path, exist_ok=True)

        scenarios = tf.data.TFRecordDataset(file)

        # iterate scenarios in the test file
        for scenario in scenarios:
            parsed_data = scenario_pb2.Scenario()
            parsed_data.ParseFromString(scenario.numpy())
            simulator.load_scenario(parsed_data)
            logging.info(f'Scenario: {simulator.scenario_id}')

            obs = simulator.reset()
            done = False

            try:
                # initialize
                ego_control = None
                q0 = None
                case_output_A = []
                case_output_B = []
                while not done:
                    logging.info(f'Time: {simulator.timestep - 19}')
                    ego = torch.from_numpy(obs[0]).to(args.device)
                    neighbors = torch.from_numpy(obs[1]).to(args.device)
                    lanes = torch.from_numpy(obs[2]).to(args.device)
                    crosswalks = torch.from_numpy(obs[3]).to(args.device)
                    ref_line = torch.from_numpy(obs[4]).to(args.device).squeeze(0)
                    current_state = torch.cat([ego.unsqueeze(1), neighbors[..., :-1]], dim=1)[:, :, -1]
                    norm_gt_data, gt_data = obs[5], obs[6]

                    ground_truth = torch.from_numpy(norm_gt_data).to(args.device).unsqueeze(0)  # N, T, F

                    # for testing: get ego action from ground truth for the first time step
                    if ego_control is None:
                        ego_control_acceleration, ego_control_yaw_rate, feasible = reconstruct_ego_control(ego, ground_truth)
                        ego_control = torch.from_numpy(
                            np.column_stack((ego_control_acceleration, ego_control_yaw_rate))).to(
                            args.device).unsqueeze(0)

                    # world model: learned interaction dynamics (A, B) of the current frame
                    wm = query_world_model(predictor, ego, neighbors, lanes, crosswalks, ego_control,
                                           ground_truth, './testing_log/')
                    output_A, output_B = wm['output_A'], wm['output_B']
                    case_output_A.append(output_A.cpu().numpy())
                    case_output_B.append(output_B.cpu().numpy())
                    prediction = wm['prediction'][:, 1:].cpu().numpy()[0]

                    # MPC plan against the predicted responses of the neighbours
                    plan, q0, prediction_from_plan, _ = plan_step(output_A, output_B, ego, neighbors,
                                                                  ref_line, q0, prediction)

                    obs, done, info = simulator.step(plan, prediction_from_plan)
                    logging.info(f'Collision: {info[0]}, Off-route: {info[1]}')

                    # render
                    if args.render:
                        simulator.render(video_path, case_output_A, case_output_B)

                # save animation
                if args.save:
                    simulator.save_animation(video_path)

            except Exception:
                continue


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Closed-loop Evaluation')
    parser.add_argument('--name', type=str, default='Test1')
    parser.add_argument('--test_set', type=str, default='./data/training_20s',
                        help='path to the raw Waymo (20s) scenarios used for closed-loop simulation')
    parser.add_argument('--model_path', type=str,
                        default='training_log/Exp1/model_20.pth')
    parser.add_argument('--render', action="store_true", help='render the scene', default=True)
    parser.add_argument('--save', action="store_true", help='save the animation', default=True)
    parser.add_argument('--device', type=str, help='run on which device', default='cuda')
    parser.add_argument('--mode', type=str, default='MATS')  # TP or MATS
    parser.add_argument('--save_AB', action='store_true', default=False)
    args = parser.parse_args()
    closed_loop_eval()
