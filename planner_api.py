import sys
import os
import argparse
from datetime import datetime

import numpy as np
import torch

from utils.train_utils import *
from utils.plot_utils import *
from model_dynamic.predictor_dynamic import Predictor


def planner_api(args, valid_sample_path, predictor, log_path):
    """Run the predictor on a single processed scenario and return the learned
    interaction dynamics matrices (A, B), mode scores, and the raw scene data."""
    log_path_test_AB = os.path.join(log_path, 'test_AB')
    epoch = 1
    anneal_prob = 1
    data = np.load(valid_sample_path)

    ego = torch.from_numpy(data['ego']).to(args.device).unsqueeze(0)
    neighbors = torch.from_numpy(data['neighbors']).to(args.device).unsqueeze(0)
    ref_line_info = torch.from_numpy(data['ref_line']).to(args.device).unsqueeze(0)
    map_lanes = torch.from_numpy(data['map_lanes']).to(args.device).unsqueeze(0)
    map_crosswalks = torch.from_numpy(data['map_crosswalks']).to(args.device).unsqueeze(0)

    ground_truth = torch.from_numpy(data['gt_future_states']).to(args.device).unsqueeze(0)
    ground_truth_sur = ground_truth[:, 1:, :, :5]
    ground_truth_ego = ground_truth[:, :1, :, :5]

    ego_control_acceleration = data['ego_control_acceleration']
    ego_control_yaw_rate = data['ego_control_yaw_rate']
    ego_gt_control = np.column_stack((ego_control_acceleration, ego_control_yaw_rate))
    ego_gt_control = torch.from_numpy(ego_gt_control).to(args.device).unsqueeze(0)
    predictor.eval()
    batch_idx = 0
    prediction_assist = None

    weights_all_gt = torch.ne(ground_truth[:, :, :, :2], 0)
    weights_all_pred = weights_all_gt.clone()
    mask = weights_all_pred[:, :, :-1, :] == False
    weights_all_pred[:, :, 1:, :] = weights_all_pred[:, :, 1:, :] & (~mask)

    # output_A: B, 3, 50, 40, 40 ; output_B: B, 3, 50, 40, 2
    with torch.no_grad():
        predictions, scores, predictions_dynamic, (output_A, output_B) = predictor(ego,
                                                                                   neighbors,
                                                                                   map_lanes,
                                                                                   map_crosswalks,
                                                                                   ego_gt_control,
                                                                                   ground_truth_sur,
                                                                                   ground_truth_ego,
                                                                                   anneal_prob,
                                                                                   log_path_test_AB, epoch, batch_idx,
                                                                                   prediction_assist)
        loss, prediction_loss, prediction_loss_dyn \
            = surrounding_agent_loss(predictions, predictions_dynamic, scores, ground_truth, weights_all_pred)

        # select prediction in the best mode
        prediction, prediction_dynamic = select_future_prediction(predictions, predictions_dynamic, scores)

        visualize_trajectories(prediction,
                               ground_truth[:, :, :, :2],
                               prediction_dynamic,
                               epoch, batch_idx,
                               weights_all_gt,
                               weights_all_pred,
                               save_path=f"./training_log/{args.name}/plot",
                               in_training='True')

        sys.stdout.write(f"\rPrediction Loss: {prediction_loss.item():>.4f} ")
        sys.stdout.flush()
    return output_A[0], output_B[0], scores[0], data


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
    predictor = Predictor(50, args).to(args.device)  # 50 = prediction horizon (steps)
    predictor.load_state_dict(torch.load(args.model_path))

    # output_A: [3, 50, 40, 40] ; output_B: [3, 50, 40, 2]
    output_A, output_B, score, scene_data = planner_api(args, args.valid_sample_path, predictor, log_path)
