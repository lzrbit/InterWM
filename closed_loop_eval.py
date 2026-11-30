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
from model_dynamic.predictor_dynamic import Predictor
from waymo_open_dataset.protos import scenario_pb2
from feasibility_utils import reconstruct_ego_control

from MPC_utils.utils import (load_model, load_data_set, predicted_dynamics, get_recorded_robot_controls,
                                            update_obstacles_from_predictions, predict_future_states)
from MPC_utils.structs import (get_scene_info, ControlLimits, DynamicsModel,
                                              PredictionSettings, init_node_obstacles)
from MPC_utils.path_handling import load_splines, SplinePath, find_best_s, get_path_obj
from MPC_utils.mpc import MPCProblem, MPCValues, initial_guess

DT = 0.1
PLAN_HORIZON = 51  # long planning horizon makes the MPC harder to solve
PREDICTION_HORIZON = 50
SIMULATION_DURATION = 20
PLANNER = None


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
    predictor = Predictor(PREDICTION_HORIZON, args).to(args.device)
    predictor.load_state_dict(torch.load(args.model_path, map_location=args.device))
    predictor.eval()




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
                    ground_truth_sur = ground_truth[:, 1:, :, :5]
                    ground_truth_ego = ground_truth[:, :1, :, :5]
                    anneal_prob = 1

                    # for testing: get ego action from ground truth for the first time step
                    if ego_control is None:
                        ego_control_acceleration, ego_control_yaw_rate, feasible = reconstruct_ego_control(ego, ground_truth)
                        ego_control = torch.from_numpy(
                            np.column_stack((ego_control_acceleration, ego_control_yaw_rate))).to(
                            args.device).unsqueeze(0)

                    weights_all_gt = torch.ne(ground_truth[:, :, :, :2], 0)  #  weights_sur_gt  B, 11, 50, 2
                    # B, _, T, _ = weights_sur_gt.shape
                    weights_all_pred = weights_all_gt.clone()
                    mask = weights_all_pred[:, :, :-1, :] == False  # B, 11, 50, 2
                    weights_all_pred[:, :, 1:, :] = weights_all_pred[:, :, 1:, :] & (~mask)
                    batch_idx = 0
                    prediction_assist = None
                    log_path_test_AB = './testing_log/'
                    epoch = 1

                    # predict
                    with torch.no_grad():
                        predictions, scores, predictions_dynamic, (output_A, output_B) = predictor(ego,
                                                                                                    neighbors,
                                                                                                    lanes,
                                                                                                    crosswalks,
                                                                                                    ego_control,
                                                                                                    ground_truth_sur,
                                                                                                    ground_truth_ego,
                                                                                                    anneal_prob,
                                                                                                    log_path_test_AB,
                                                                                                    epoch, batch_idx,
                                                                                                    prediction_assist)
                        case_output_A.append(output_A.cpu().numpy())
                        case_output_B.append(output_B.cpu().numpy())

                        loss, prediction_loss, prediction_loss_dyn \
                            = surrounding_agent_loss(predictions, predictions_dynamic, scores, ground_truth,
                                                     weights_all_pred)
                        prediction_, prediction_dynamic = select_future_prediction(predictions, predictions_dynamic,
                                                                                   scores)
                        prediction = prediction_[:, 1:].cpu().numpy()[0]

                    # ---- MPC settings ----
                    # generate robot's reference path
                    path_obj = get_path_obj(ref_line[:, 0], ref_line[:, 1])

                    # MPC parameters, constraints and settings
                    # control_limits_obj = ControlLimits(0.7, -0.7, 4.0, -5.0, 12.0, 0.0)
                    control_limits_obj = ControlLimits(0.5, -0.5, 3.0, -3.0, 12.0, 0.0)
                    dynamics_obj = DynamicsModel(4, 2, control_limits_obj)
                    iteration_num = 1
                    num_modes = 1

                    # ---- MPC initialize ---- # 
                    state_star = []  # optimal solution

                    # robot initial state
                    if q0 is None:
                        robot_history = ego.cpu().squeeze(0).numpy()
                        q0 = [robot_history[-1, i] for i in
                              range(3)]  # x, y, heading  # the final state of the train data is the current state
                        q0.append(np.sqrt(robot_history[-1, 3] ** 2 + robot_history[-1, 4] ** 2))  # v
                        q0.append(0)  # s
                        q0[4] = find_best_s(q0, path_obj, enable_global_search=True)

                    # all nodes' initial states
                    q_pred0 = np.zeros(output_A.shape[-1])
                    # for the AB dynamics the state order is x, y, v, heading
                    q_pred0[0: 2] = q0[0: 2]
                    q_pred0[2] = q0[3]
                    q_pred0[3] = q0[2]

                    non_robots = neighbors.cpu().squeeze(0).numpy()
                    non_robots_current_state = non_robots[:, -1, :]
                    non_robots_num = np.count_nonzero(np.sum(non_robots_current_state, axis=1))
                    for i in range(non_robots_num):
                        j = i + 1
                        q_pred0[j * 4: j * 4 + 4] = non_robots_current_state[i, [0, 1, 3, 4]]

                    mpc_vals_obj = MPCValues(path_obj, initial_state=q0,
                                                num_modes=num_modes, horizon=PLAN_HORIZON,
                                                consensus_horizon=4, obstacle_horizon=int(PLAN_HORIZON * 0.9),
                                                num_obstacles=non_robots_num, timestep=DT)

                    # make first predictions for obstacle constraints
                    init_node_obstacles(mpc_vals_obj)

                    # get initial prediction using dummy ego action
                    u_pred = np.zeros(shape=(PREDICTION_HORIZON, 2))
                    q_pred = [predict_future_states(PREDICTION_HORIZON, q_pred0, u_pred, output_A, output_B, [], j) for
                                j in range(0, mpc_vals_obj.num_modes)]

                    update_obstacles_from_predictions(q_pred, mpc_vals_obj)

                    # initial solution guess
                    initial_state_plan, initial_control_plan = initial_guess(mpc_vals_obj)

                    for i in range(iteration_num):
                        # construct MPC
                        mpc = MPCProblem(dynamics_obj, mpc_vals_obj,
                                            initial_state_plan, initial_control_plan, planner=PLANNER)

                        # solve problem
                        state_star, control_star = mpc.solve()  # state_star include current state

                        # update initial solution for MPC
                        initial_state_plan = state_star.copy()
                        initial_control_plan = control_star.copy()

                        # update self dynamics with new plan
                        mpc_vals_obj.re_linearize_dynamics(initial_state_plan, initial_control_plan)

                        # update prediction on obstacles (without map offset)
                        u_pred = initial_control_plan[0:2,
                                    0:PREDICTION_HORIZON]  # use control from optimization solution
                        u_pred = u_pred.T
                        q_pred = [predict_future_states(PREDICTION_HORIZON, q_pred0, u_pred, output_A, output_B, [], j)
                                    for j in
                                    range(0, mpc_vals_obj.num_modes)]

                        # align obstacles' positions
                        update_obstacles_from_predictions(q_pred, mpc_vals_obj)

                        # take one step
                        plan = state_star[:3, 1:].T
                        q0 = state_star[:, 1]

                    # update render with prediction from planning
                    q_pred_obstacle = q_pred[0][4:, 1:]
                    prediction_from_plan = np.zeros_like(prediction)

                    indices = np.arange(0, 40, 4)
                    prediction_from_plan[:, :, 0] = q_pred_obstacle[indices, :]
                    prediction_from_plan[:, :, 1] = q_pred_obstacle[indices + 1, :]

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
