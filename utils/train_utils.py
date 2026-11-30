import torch
import logging
import random
import numpy as np
from torch.utils.data import Dataset
from torch.nn import functional as F

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def init_logging(log_file: str, level: str = "INFO"):
    logging.basicConfig(filename=log_file, filemode='w',
                        level=getattr(logging, level, None),
                        format='[%(levelname)s %(asctime)s] %(message)s',
                        datefmt='%m-%d %H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler())


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class InteractiveDrivingDataset(Dataset):
    """Loads pre-processed Waymo scenarios together with the reconstructed ego control."""

    def __init__(self, file_list):
        self.data_list = file_list

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        retries = 3
        for attempt in range(retries):
            try:
                data = np.load(self.data_list[idx])
                ego = data['ego']
                neighbors = data['neighbors']
                ref_line = data['ref_line']
                map_lanes = data['map_lanes']
                map_crosswalks = data['map_crosswalks']
                gt_future_states = data['gt_future_states']
                ego_control_acceleration = data['ego_control_acceleration']
                ego_control_yaw_rate = data['ego_control_yaw_rate']
                ego_gt_control = np.column_stack((ego_control_acceleration, ego_control_yaw_rate))
                return ego, neighbors, map_lanes, map_crosswalks, ref_line, gt_future_states, ego_gt_control

            except Exception as e:
                print(f"Attempt {attempt+1} - Error loading {self.data_list[idx]}: {e}")
                if attempt == retries - 1:
                    return None


def surrounding_agent_loss(predictions, predictions_dynamic, scores, ground_truth, weights_sur_pred):
    # predictions:          B, 3, N+1, 50, 3
    # predictions_dynamic:  B, 3, N+1, 50, 3 (kinematic-only rollout)
    # ground_truth:         B, N+1, 50, 2
    global best_mode
    predictions = predictions * weights_sur_pred.unsqueeze(1)

    # multi-modal error sampled every 1s (index 9::10)
    prediction_distance = torch.norm(predictions[:, :, :, 9::10, :2] - ground_truth[:, None, :, 9::10, :2], dim=-1)
    prediction_dyn_distance = torch.norm(predictions_dynamic[:, :, :, 9::10, :2] - ground_truth[:, None, :, 9::10, :2], dim=-1)

    prediction_distance = prediction_distance.mean(-1).sum(-1)
    prediction_dyn_distance = prediction_dyn_distance.mean(-1).sum(-1)

    best_mode = torch.argmin(prediction_distance, dim=-1)
    score_loss = F.cross_entropy(scores, best_mode)

    best_mode_prediction = torch.stack([predictions[i, m] for i, m in enumerate(best_mode)])
    prediction = best_mode_prediction
    prediction_loss: torch.tensor = 0
    for i in range(0, prediction.shape[1]):
        prediction_loss += F.l1_loss(prediction[:, i, :, :2], ground_truth[:, i, :, :2])
        prediction_loss += F.l1_loss(prediction[:, i, -1, :2], ground_truth[:, i, -1, :2])

    best_mode_prediction_dyn = torch.stack([predictions_dynamic[i, m] for i, m in enumerate(best_mode)])
    prediction_dyn = best_mode_prediction_dyn
    prediction_dyn_loss: torch.tensor = 0
    for i in range(0, prediction.shape[1]):
        prediction_dyn_loss += F.l1_loss(prediction_dyn[:, i, :, :2], ground_truth[:, i, :, :2])
        prediction_dyn_loss += F.l1_loss(prediction_dyn[:, i, -1, :2], ground_truth[:, i, -1, :2])

    return 0.5 * prediction_loss + score_loss, 0.5 * prediction_loss, 0.5 * prediction_dyn_loss


def select_future_prediction(predictions, predictions_dynamic, scores):
    # i indexes the batch dimension, m the selected mode
    prediction = torch.stack([predictions[i, m] for i, m in enumerate(best_mode)])
    prediction_dynamic = torch.stack([predictions_dynamic[i, m] for i, m in enumerate(best_mode)])
    return prediction, prediction_dynamic


def motion_metrics(prediction_trajectories, ground_truth_trajectories, weights):
    prediction_trajectories = prediction_trajectories * weights
    prediction_distance = torch.norm(prediction_trajectories[:, :, :, :2] - ground_truth_trajectories[:, :, :, :2], dim=-1)

    predictorADE = torch.mean(prediction_distance, dim=-1)
    predictorADE = torch.masked_select(predictorADE, weights[:, :, 0, 0])
    predictorADE = torch.mean(predictorADE)
    predictorFDE = prediction_distance[:, :, -1]
    predictorFDE = torch.masked_select(predictorFDE, weights[:, :, 0, 0])
    predictorFDE = torch.mean(predictorFDE)

    return predictorADE.item(), predictorFDE.item()
