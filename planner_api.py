"""Planner API: the single entry point to the InterWM planner.

Every script that runs the InterWM world model or its MPC planner goes through this module
(`closed_loop_eval.py` and the command line below); none of them builds the network or the MPC
problem itself.

    load_predictor(args, model_path)            -> trained world model, in eval mode
    query_world_model(predictor, ...)           -> learned interaction dynamics (A, B), mode scores
                                                   and the predicted neighbour trajectories
    plan_step(output_A, output_B, ...)          -> one MPC plan of the ego vehicle against the
                                                   neighbour responses predicted by (A, B)
    planner_api(args, sample_path, predictor)   -> query_world_model on one processed .npz sample

Command line (single processed scene, prints the shapes of the learned matrices):

    python planner_api.py --valid_sample_path ./data/waymo_processed_step_2/u_ego_<scenario>_<t>.npz \
        --model_path training_log/my_experiment/model_20.pth --device cuda
"""
import sys
import os
import argparse
from datetime import datetime

import numpy as np
import torch

from utils.train_utils import *
from utils.plot_utils import *
from model_dynamic.predictor_dynamic import Predictor
from MPC_utils.utils import update_obstacles_from_predictions, predict_future_states
from MPC_utils.structs import ControlLimits, DynamicsModel, init_node_obstacles
from MPC_utils.path_handling import find_best_s, get_path_obj
from MPC_utils.mpc import MPCProblem, MPCValues, initial_guess

DT = 0.1                 # s
PLAN_HORIZON = 51        # MPC horizon (steps); a longer horizon makes the MPC harder to solve
PREDICTION_HORIZON = 50  # world-model horizon (steps)
PLANNER = None


# --------------------------------------------------------------------------- world model
def load_predictor(args, model_path, horizon=PREDICTION_HORIZON):
    """Build the InterWM world model and load trained weights (eval mode)."""
    predictor = Predictor(horizon, args).to(args.device)
    predictor.load_state_dict(torch.load(model_path, map_location=args.device))
    predictor.eval()
    return predictor


def query_world_model(predictor, ego, neighbors, lanes, crosswalks, ego_control, ground_truth,
                      log_path_AB, epoch=1, batch_idx=0):
    """One forward pass of the world model.

    ground_truth: [1, N, T, F] normalised future states (used for the loss terms only).
    Returns a dict with the per-step dynamics matrices output_A [1, modes, T, 40, 40] and
    output_B [1, modes, T, 40, 2], the mode scores, the best-mode predictions and the
    prediction losses.
    """
    ground_truth_sur = ground_truth[:, 1:, :, :5]
    ground_truth_ego = ground_truth[:, :1, :, :5]
    anneal_prob = 1
    prediction_assist = None

    weights_all_gt = torch.ne(ground_truth[:, :, :, :2], 0)
    weights_all_pred = weights_all_gt.clone()
    mask = weights_all_pred[:, :, :-1, :] == False
    weights_all_pred[:, :, 1:, :] = weights_all_pred[:, :, 1:, :] & (~mask)

    predictor.eval()
    with torch.no_grad():
        predictions, scores, predictions_dynamic, (output_A, output_B) = predictor(ego,
                                                                                   neighbors,
                                                                                   lanes,
                                                                                   crosswalks,
                                                                                   ego_control,
                                                                                   ground_truth_sur,
                                                                                   ground_truth_ego,
                                                                                   anneal_prob,
                                                                                   log_path_AB, epoch, batch_idx,
                                                                                   prediction_assist)
        loss, prediction_loss, prediction_loss_dyn \
            = surrounding_agent_loss(predictions, predictions_dynamic, scores, ground_truth, weights_all_pred)
        # select prediction in the best mode
        prediction, prediction_dynamic = select_future_prediction(predictions, predictions_dynamic, scores)

    return dict(output_A=output_A, output_B=output_B, scores=scores,
                prediction=prediction, prediction_dynamic=prediction_dynamic,
                prediction_loss=prediction_loss, prediction_loss_dyn=prediction_loss_dyn,
                weights_all_gt=weights_all_gt, weights_all_pred=weights_all_pred)


# --------------------------------------------------------------------------- MPC planner
def plan_step(output_A, output_B, ego, neighbors, ref_line, q0, prediction,
              iteration_num=1, num_modes=1):
    """Plan the ego motion with the MPC against the responses predicted by the world model.

    output_A, output_B: world-model matrices of the current frame (see query_world_model).
    ego, neighbors, ref_line: observation tensors of the current frame.
    q0: current ego state [x, y, heading, v, s], or None at the first step of a scenario.
    prediction: [N, T, F] neighbour prediction array, used for the shape of the returned
    prediction_from_plan.
    Returns (plan [T, 3], q0 of the next step, prediction_from_plan [N, T, F], state_star).
    """
    # generate robot's reference path
    path_obj = get_path_obj(ref_line[:, 0], ref_line[:, 1])

    # MPC parameters, constraints and settings
    control_limits_obj = ControlLimits(0.5, -0.5, 3.0, -3.0, 12.0, 0.0)
    dynamics_obj = DynamicsModel(4, 2, control_limits_obj)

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

    plan = None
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
        u_pred = initial_control_plan[0:2, 0:PREDICTION_HORIZON]  # use control from optimization solution
        u_pred = u_pred.T
        q_pred = [predict_future_states(PREDICTION_HORIZON, q_pred0, u_pred, output_A, output_B, [], j)
                  for j in range(0, mpc_vals_obj.num_modes)]

        # align obstacles' positions
        update_obstacles_from_predictions(q_pred, mpc_vals_obj)

        # take one step
        plan = state_star[:3, 1:].T
        q0 = state_star[:, 1]

    # neighbour positions predicted under the planned ego controls
    q_pred_obstacle = q_pred[0][4:, 1:]
    prediction_from_plan = np.zeros_like(prediction)
    indices = np.arange(0, 40, 4)
    prediction_from_plan[:, :, 0] = q_pred_obstacle[indices, :]
    prediction_from_plan[:, :, 1] = q_pred_obstacle[indices + 1, :]

    return plan, q0, prediction_from_plan, state_star


# --------------------------------------------------------------------------- single sample
def planner_api(args, valid_sample_path, predictor, log_path):
    """Run the world model on a single processed scenario and return the learned
    interaction dynamics matrices (A, B), mode scores, and the raw scene data."""
    log_path_test_AB = os.path.join(log_path, 'test_AB')
    epoch = 1
    batch_idx = 0
    data = np.load(valid_sample_path)

    ego = torch.from_numpy(data['ego']).to(args.device).unsqueeze(0)
    neighbors = torch.from_numpy(data['neighbors']).to(args.device).unsqueeze(0)
    map_lanes = torch.from_numpy(data['map_lanes']).to(args.device).unsqueeze(0)
    map_crosswalks = torch.from_numpy(data['map_crosswalks']).to(args.device).unsqueeze(0)
    ground_truth = torch.from_numpy(data['gt_future_states']).to(args.device).unsqueeze(0)

    ego_control_acceleration = data['ego_control_acceleration']
    ego_control_yaw_rate = data['ego_control_yaw_rate']
    ego_gt_control = np.column_stack((ego_control_acceleration, ego_control_yaw_rate))
    ego_gt_control = torch.from_numpy(ego_gt_control).to(args.device).unsqueeze(0)

    out = query_world_model(predictor, ego, neighbors, map_lanes, map_crosswalks, ego_gt_control,
                            ground_truth, log_path_test_AB, epoch, batch_idx)

    visualize_trajectories(out['prediction'],
                           ground_truth[:, :, :, :2],
                           out['prediction_dynamic'],
                           epoch, batch_idx,
                           out['weights_all_gt'],
                           out['weights_all_pred'],
                           save_path=f"./training_log/{args.name}/plot",
                           in_training='True')

    sys.stdout.write(f"\rPrediction Loss: {out['prediction_loss'].item():>.4f} ")
    sys.stdout.flush()
    return out['output_A'][0], out['output_B'][0], out['scores'][0], data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Planner API (single-scene world-model extraction)')
    current_datetime = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    parser.add_argument('--name', type=str, help='log name', default=current_datetime)
    parser.add_argument('--valid_sample_path', type=str, help='path to a single processed .npz sample',
                        default='./data/waymo_processed_step_2/u_ego_9b0464a6e1127096_20.npz')
    parser.add_argument('--seed', type=int, help='fix random seed', default=42)
    parser.add_argument("--num_workers", type=int, default=0, help="number of dataloader workers")
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--mode', type=str, default='MATS')   # TP or MATS
    parser.add_argument('--save_AB', action='store_true', default=False)
    parser.add_argument('--model_path', type=str, default='training_log/Exp1/model_20.pth')
    args = parser.parse_args()

    log_path = f"./training_log/{args.name}/"
    os.makedirs(log_path, exist_ok=True)
    predictor = load_predictor(args, args.model_path)

    # output_A: [3, 50, 40, 40] ; output_B: [3, 50, 40, 2]
    output_A, output_B, score, scene_data = planner_api(args, args.valid_sample_path, predictor, log_path)
    print(f"\nA: {tuple(output_A.shape)}  B: {tuple(output_B.shape)}  mode scores: {score.cpu().numpy()}")
