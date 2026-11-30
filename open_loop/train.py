import sys
import csv
import gzip
import glob
import time
import random
import logging
import os
import argparse

import numpy as np
import torch
from torch import nn, optim
from torch.nn import functional as F
from torch.utils.data import DataLoader

from utils.train_utils import init_logging, set_seed, InteractiveDrivingDataset
from .planning_utils import bicycle_model, select_future, mfma_loss, planning_metrics
from .model.predictor import Predictor


# Tensor layout of a training batch (B = batch size, N = number of neighbours = 10,
# T = future horizon = 50):
#   ego:            B, 20, 8     (x, y, heading, vx, vy, length, width, height)
#   neighbors:      B, N, 20, 9  (ego features + object type)
#   map_lanes:      B, N+1, 6, 100, 17
#   map_crosswalks: B, N+1, 4, 100, 3
#   ref_line:       B, 1200, 5
#   ground_truth:   B, N+1, T, 5


def run_planner(planner, plan, prediction, ref_line_info, current_state, cost_function_weights, ego):
    planner_inputs = {
        "control_variables": plan.view(-1, 100),  # initial control sequence
        "predictions": prediction,
        "ref_line_info": ref_line_info,
        "current_state": current_state
    }
    for i in range(cost_function_weights.shape[1]):
        planner_inputs[f'cost_function_weight_{i+1}'] = cost_function_weights[:, i].unsqueeze(1)

    final_values, info = planner.layer.forward(planner_inputs)
    plan = final_values["control_variables"].view(-1, 50, 2)
    plan = bicycle_model(plan, ego[:, -1])[:, :, :3]

    return plan


def planning_loss(planner, plan, ground_truth):
    plan_cost = planner.objective.error_metric().mean() / planner.objective.dim()
    plan_loss = F.smooth_l1_loss(plan, ground_truth[:, 0, :, :3])
    plan_loss += F.smooth_l1_loss(plan[:, -1], ground_truth[:, 0, -1, :3])

    return plan_loss, plan_cost


def train_epoch(data_loader, predictor, planner, optimizer, use_planning):
    epoch_loss = []
    epoch_metrics = []
    current = 0
    size = len(data_loader.dataset)
    predictor.train()
    start_time = time.time()

    for batch in data_loader:
        ego = batch[0].to(args.device)
        neighbors = batch[1].to(args.device)
        map_lanes = batch[2].to(args.device)
        map_crosswalks = batch[3].to(args.device)
        ref_line_info = batch[4].to(args.device)
        ground_truth = batch[5].to(args.device)
        current_state = torch.cat([ego.unsqueeze(1), neighbors[..., :-1]], dim=1)[:, :, -1]
        weights = torch.ne(ground_truth[:, 1:, :, :3], 0)

        # predict
        optimizer.zero_grad()
        plans, predictions, scores, cost_function_weights = predictor(ego, neighbors, map_lanes, map_crosswalks)
        plan_trajs = torch.stack([bicycle_model(plans[:, i], ego[:, -1])[:, :, :3] for i in range(3)], dim=1)
        loss, best_mode = mfma_loss(plan_trajs, predictions, scores, ground_truth, weights)

        # plan
        if use_planning:
            plan, prediction = select_future(plans, predictions, best_mode=best_mode)
            plan = run_planner(planner, plan, prediction, ref_line_info, current_state, cost_function_weights, ego)
            plan_loss, plan_cost = planning_loss(planner, plan, ground_truth)
            loss += plan_loss + 1e-3 * plan_cost
        else:
            plan, prediction = select_future(plan_trajs, predictions, best_mode=best_mode)

        loss.backward()
        nn.utils.clip_grad_norm_(predictor.parameters(), 5)
        optimizer.step()

        metrics = planning_metrics(plan, prediction, ground_truth, weights)
        epoch_metrics.append(metrics)
        epoch_loss.append(loss.item())

        current += batch[0].shape[0]
        if use_planning:
            sys.stdout.write(f"\rTrain Progress: [{current:>6d}/{size:>6d}]  Loss: {loss.item():>.3f}  Plan Loss: {plan_loss.item():>.3f}  {(time.time()-start_time)/current:>.4f}s/sample")
        else:
            sys.stdout.write(f"\rTrain Progress: [{current:>6d}/{size:>6d}]  Loss: {loss.item():>.3f}  {(time.time()-start_time)/current:>.4f}s/sample")
        sys.stdout.flush()

    epoch_metrics = np.array(epoch_metrics)
    plannerADE, plannerFDE = np.mean(epoch_metrics[:, 0]), np.mean(epoch_metrics[:, 1])
    predictorADE, predictorFDE = np.mean(epoch_metrics[:, 2]), np.mean(epoch_metrics[:, 3])
    epoch_metrics = [plannerADE, plannerFDE, predictorADE, predictorFDE]
    logging.info(f'\nplannerADE: {plannerADE:.4f}, plannerFDE: {plannerFDE:.4f}, predictorADE: {predictorADE:.4f}, predictorFDE: {predictorFDE:.4f}')

    return np.mean(epoch_loss), epoch_metrics


def valid_epoch(data_loader, predictor, planner, use_planning):
    epoch_loss = []
    epoch_metrics = []
    current = 0
    size = len(data_loader.dataset)
    predictor.eval()
    start_time = time.time()

    for batch in data_loader:
        ego = batch[0].to(args.device)
        neighbors = batch[1].to(args.device)
        map_lanes = batch[2].to(args.device)
        map_crosswalks = batch[3].to(args.device)
        ref_line_info = batch[4].to(args.device)
        ground_truth = batch[5].to(args.device)
        current_state = torch.cat([ego.unsqueeze(1), neighbors[..., :-1]], dim=1)[:, :, -1]
        weights = torch.ne(ground_truth[:, 1:, :, :3], 0)

        with torch.no_grad():
            plans, predictions, scores, cost_function_weights = predictor(ego, neighbors, map_lanes, map_crosswalks)
            plan_trajs = torch.stack([bicycle_model(plans[:, i], ego[:, -1])[:, :, :3] for i in range(3)], dim=1)
            loss, best_mode = mfma_loss(plan_trajs, predictions, scores, ground_truth, weights)

        if use_planning:
            plan, prediction = select_future(plans, predictions, best_mode=best_mode)
            with torch.no_grad():
                plan = run_planner(planner, plan, prediction, ref_line_info, current_state, cost_function_weights, ego)
            plan_loss, plan_cost = planning_loss(planner, plan, ground_truth)
            loss += plan_loss + 1e-3 * plan_cost
        else:
            plan, prediction = select_future(plan_trajs, predictions, best_mode=best_mode)

        metrics = planning_metrics(plan, prediction, ground_truth, weights)
        epoch_metrics.append(metrics)
        epoch_loss.append(loss.item())

        current += batch[0].shape[0]
        sys.stdout.write(f"\rValid Progress: [{current:>6d}/{size:>6d}]  Loss: {np.mean(epoch_loss):>.4f}  {(time.time()-start_time)/current:>.4f}s/sample")
        sys.stdout.flush()

    epoch_metrics = np.array(epoch_metrics)
    plannerADE, plannerFDE = np.mean(epoch_metrics[:, 0]), np.mean(epoch_metrics[:, 1])
    predictorADE, predictorFDE = np.mean(epoch_metrics[:, 2]), np.mean(epoch_metrics[:, 3])
    epoch_metrics = [plannerADE, plannerFDE, predictorADE, predictorFDE]
    logging.info(f'\nval-plannerADE: {plannerADE:.4f}, val-plannerFDE: {plannerFDE:.4f}, val-predictorADE: {predictorADE:.4f}, val-predictorFDE: {predictorFDE:.4f}')

    return np.mean(epoch_loss), epoch_metrics


def model_training():
    # logging
    log_path = f"./training_log/{args.name}/"
    os.makedirs(log_path, exist_ok=True)
    init_logging(log_file=log_path + 'train.log')

    logging.info("------------- {} -------------".format(args.name))
    logging.info("Batch size: {}".format(args.batch_size))
    logging.info("Learning rate: {}".format(args.learning_rate))
    logging.info("Use integrated planning module: {}".format(not args.no_planning))
    logging.info("Use device: {}".format(args.device))

    set_seed(args.seed)

    predictor = Predictor(50).to(args.device)  # 50 = prediction horizon (steps)

    # differentiable planner (requires theseus-ai)
    if not args.no_planning:
        from .model.planner import MotionPlanner
        trajectory_len, feature_len = 50, 9
        planner = MotionPlanner(trajectory_len, feature_len, args.device)
    else:
        planner = None

    # optimizer and learning-rate schedule
    optimizer = optim.Adam(predictor.parameters(), lr=args.learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=4, gamma=0.5)

    if args.split_file:
        # released split (data_split/clips.csv.gz): one row per clip with its scenario_id, t and split
        train_files_list, valid_files_list = [], []
        with gzip.open(args.split_file, 'rt') if args.split_file.endswith('.gz') else open(args.split_file) as f:
            for row in csv.DictReader(f):
                path = os.path.join(args.train_set, f"u_ego_{row['scenario_id']}_{row['t']}.npz")
                (train_files_list if row['split'] == 'train' else valid_files_list).append(path)
        all_files = train_files_list + valid_files_list
    else:
        # split the processed files into train / validation (90 / 10)
        all_files = glob.glob(os.path.join(args.train_set, '*'))
        random.shuffle(all_files)
        split_index = int(0.9 * len(all_files))
        train_files_list = all_files[:split_index]
        valid_files_list = all_files[split_index:]

    # record the file split for reproducibility
    for file_name, file_list in [('selected_files_all.txt', all_files),
                                 ('selected_files_train.txt', train_files_list),
                                 ('selected_files_val.txt', valid_files_list)]:
        with open(os.path.join(log_path, file_name), 'w') as file:
            for filepath in file_list:
                file.write(filepath + '\n')

    train_set = InteractiveDrivingDataset(train_files_list)
    valid_set = InteractiveDrivingDataset(valid_files_list)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    valid_loader = DataLoader(valid_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    logging.info("Dataset Prepared: {} train data, {} validation data\n".format(len(train_set), len(valid_set)))

    # training loop
    for epoch in range(args.train_epochs):
        logging.info(f"Epoch {epoch+1}/{args.train_epochs}")

        # the predictor is pre-trained without the planner for the first epochs
        use_planning = planner is not None and epoch >= args.pretrain_epochs

        train_loss, train_metrics = train_epoch(train_loader, predictor, planner, optimizer, use_planning)
        val_loss, val_metrics = valid_epoch(valid_loader, predictor, planner, use_planning)

        # save to training log
        log = {'epoch': epoch+1, 'loss': train_loss, 'lr': optimizer.param_groups[0]['lr'], 'val-loss': val_loss,
               'train-plannerADE': train_metrics[0], 'train-plannerFDE': train_metrics[1],
               'train-predictorADE': train_metrics[2], 'train-predictorFDE': train_metrics[3],
               'val-plannerADE': val_metrics[0], 'val-plannerFDE': val_metrics[1],
               'val-predictorADE': val_metrics[2], 'val-predictorFDE': val_metrics[3]}

        with open(os.path.join(log_path, 'train_log.csv'), 'w' if epoch == 0 else 'a') as csv_file:
            writer = csv.writer(csv_file)
            if epoch == 0:
                writer.writerow(log.keys())
            writer.writerow(log.values())

        scheduler.step()

        torch.save(predictor.state_dict(), os.path.join(log_path, f'model_{epoch+1}_{val_metrics[0]:.4f}.pth'))
        logging.info(f"Model saved in {log_path}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Training of the open-loop predictor and planner')
    parser.add_argument('--name', type=str, help='log name', default="openloop")
    parser.add_argument('--train_set', type=str, help='path to the processed training set',
                        default='./data/waymo_processed_step_2')
    parser.add_argument('--seed', type=int, help='fix random seed', default=42)
    parser.add_argument('--split_file', type=str, default=None,
                        help='use a fixed train / validation split, e.g. open_loop/data_split/clips.csv.gz')
    parser.add_argument("--num_workers", type=int, default=8, help="number of dataloader workers")
    parser.add_argument('--pretrain_epochs', type=int, help='epochs of pre-training the predictor without the planner', default=10)
    parser.add_argument('--train_epochs', type=int, help='number of training epochs', default=20)
    parser.add_argument('--batch_size', type=int, help='batch size', default=64)
    parser.add_argument('--learning_rate', type=float, help='learning rate', default=2e-4)
    parser.add_argument('--no_planning', action="store_true", help='disable the integrated planning module', default=False)
    parser.add_argument('--device', type=str, help='run on which device', default='cuda')
    args = parser.parse_args()

    model_training()
