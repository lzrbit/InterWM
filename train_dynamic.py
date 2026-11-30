import sys
import csv
import glob
import time
import random
import logging
import os
import argparse
from datetime import datetime

import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from utils.train_utils import *
from utils.plot_utils import *
from model_dynamic.predictor_dynamic import Predictor


# Tensor layout of a training batch (B = batch size, N = number of neighbours = 10,
# T = future horizon = 50):
#   ego:            B, 20, 8     (x, y, heading, vx, vy, length, width, height)
#   neighbors:      B, N, 20, 9  (ego features + object type)
#   map_lanes:      B, N+1, 6, 100, 17
#   map_crosswalks: B, N+1, 4, 100, 3
#   ref_line:       B, 1200, 5
#   ground_truth:   B, N+1, T, 5
#   ego_gt_control: B, T, 2      (reconstructed acceleration + yaw rate)


def train_epoch(epoch, data_loader, predictor, optimizer, log_path):
    anneal_prob = 1 * (epoch - 1) / 10
    epoch_loss = []
    epoch_metrics = []
    current = 0
    size = len(data_loader.dataset)
    predictor.train()
    start_time = time.time()
    batch_idx = 0
    log_path_test_AB = os.path.join(log_path, 'test_AB')
    if not os.path.exists(log_path_test_AB):
        os.makedirs(log_path_test_AB)
    error_samples = 0

    for batch in data_loader:
        batch_idx = batch_idx + 1
        ego = batch[0].to(args.device)
        neighbors = batch[1].to(args.device)
        map_lanes = batch[2].to(args.device)
        map_crosswalks = batch[3].to(args.device)
        ref_line_info = batch[4].to(args.device)
        ground_truth = batch[5].to(args.device)
        ego_gt_control = batch[6].to(args.device)
        ground_truth_sur = ground_truth[:, 1:, :, :5]
        ground_truth_ego = ground_truth[:, :1, :, :5]
        weights_all_gt = torch.ne(ground_truth[:, :, :, :2], 0)
        weights_all_pred = weights_all_gt.clone()
        mask = weights_all_pred[:, :, :-1, :] == False
        weights_all_pred[:, :, 1:, :] = weights_all_pred[:, :, 1:, :] & (~mask)

        prediction_assist = None
        optimizer.zero_grad()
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

        if batch_idx % 20 == 0:
            visualize_trajectories(prediction,
                                   ground_truth[:, :, :, :2],
                                   prediction_dynamic,
                                   epoch, batch_idx,
                                   weights_all_gt,
                                   weights_all_pred,
                                   save_path=f"./training_log/{args.name}/plot",
                                   in_training='True')

        loss.backward()
        nn.utils.clip_grad_norm_(predictor.parameters(), 5)
        optimizer.step()

        # compute metrics
        metrics = motion_metrics(prediction, ground_truth, weights_all_gt)
        epoch_metrics.append(metrics)
        epoch_loss.append(loss.item())
        current += batch[0].shape[0]

        sys.stdout.write(f"\rTrain Progress: [{current:>6d}/{size:>6d}] "
                         f"Loss: {loss.item():>.4f} "
                         f"Prediction Loss: {prediction_loss.item():>.4f} "
                         f"{(time.time()-start_time)/current:>.4f}s/sample"
                         f"---anneal_prob: {anneal_prob:>.2f}")
        sys.stdout.flush()

    # show metrics
    epoch_metrics = np.array(epoch_metrics)
    predictorADE, predictorFDE = np.mean(epoch_metrics[:, 0]), np.mean(epoch_metrics[:, 1])
    logging.info(f'\ntrain-predictorADE: {predictorADE:.4f}, train-predictorFDE: {predictorFDE:.4f} ,Error samples number:{error_samples:.4f} ')

    return np.mean(epoch_loss), epoch_metrics


def valid_epoch(epoch, data_loader, predictor, log_path):
    log_path_test_AB = os.path.join(log_path, 'test_AB')
    anneal_prob = 1
    epoch_loss = []
    epoch_metrics = []
    current = 0
    size = len(data_loader.dataset)
    predictor.eval()
    start_time = time.time()
    val_batch_idx = 0
    error_samples = 0
    for batch in data_loader:
        val_batch_idx = val_batch_idx + 1
        ego = batch[0].to(args.device)
        neighbors = batch[1].to(args.device)
        map_lanes = batch[2].to(args.device)
        map_crosswalks = batch[3].to(args.device)
        ref_line_info = batch[4].to(args.device)
        ground_truth = batch[5].to(args.device)
        ego_gt_control = batch[6].to(args.device).squeeze(1)
        ground_truth_sur = ground_truth[:, 1:, :, :5]
        ground_truth_ego = ground_truth[:, :1, :, :5]
        weights_all_gt = torch.ne(ground_truth[:, :, :, :2], 0)
        weights_all_pred = weights_all_gt.clone()
        mask = weights_all_pred[:, :, :-1, :] == False
        weights_all_pred[:, :, 1:, :] = weights_all_pred[:, :, 1:, :] & (~mask)

        prediction_assist = None
        with torch.no_grad():
            predictions, scores, predictions_dynamic, (output_A, output_B) = predictor(ego,
                                                                                       neighbors,
                                                                                       map_lanes,
                                                                                       map_crosswalks,
                                                                                       ego_gt_control,
                                                                                       ground_truth_sur,
                                                                                       ground_truth_ego,
                                                                                       anneal_prob,
                                                                                       log_path_test_AB, epoch, val_batch_idx,
                                                                                       prediction_assist)
            loss, prediction_loss, prediction_loss_dyn \
                = surrounding_agent_loss(predictions, predictions_dynamic, scores, ground_truth, weights_all_pred)

        prediction, prediction_dynamic = select_future_prediction(predictions, predictions_dynamic, scores)

        if val_batch_idx % 20 == 0:
            visualize_trajectories(prediction,
                                   ground_truth[:, :, :, :2],
                                   prediction_dynamic,
                                   epoch, val_batch_idx,
                                   weights_all_gt,
                                   weights_all_pred,
                                   save_path=f"./training_log/{args.name}/plot",
                                   in_training='False')

        metrics = motion_metrics(prediction, ground_truth, weights_all_gt)
        epoch_metrics.append(metrics)
        epoch_loss.append(loss.item())
        current += batch[0].shape[0]
        sys.stdout.write(f"\rValid Progress: [{current:>6d}/{size:>6d}] "
                         f"Loss: {loss.item():>.4f} "
                         f"Prediction Loss: {prediction_loss.item():>.4f} ")
        sys.stdout.flush()

    epoch_metrics = np.array(epoch_metrics)
    predictorADE, predictorFDE = np.mean(epoch_metrics[:, 0]), np.mean(epoch_metrics[:, 1])
    logging.info(f'\n val-predictorADE: {predictorADE:.4f}, val-predictorFDE: {predictorFDE:.4f} , Error samples number:{error_samples:.4f} ')

    return np.mean(epoch_loss), epoch_metrics


def model_training():
    # logging
    log_path = f"./training_log/{args.name}/"
    os.makedirs(log_path, exist_ok=True)
    init_logging(log_file=log_path + 'train.log')
    logging.info("Batch size: {}".format(args.batch_size))
    logging.info("Learning rate: {}".format(args.learning_rate))
    logging.info("Use device: {}".format(args.device))
    set_seed(args.seed)
    predictor = Predictor(50, args).to(args.device)  # 50 = prediction horizon (steps)

    # optimizer and learning-rate schedule
    optimizer = optim.Adam(predictor.parameters(), lr=args.learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=4, gamma=0.5)

    train_epochs = args.train_epochs
    batch_size = args.batch_size

    # split the processed files into train / validation (90 / 10)
    set_dir = args.train_set
    files_pattern = os.path.join(set_dir, '*')
    all_files = glob.glob(files_pattern)
    random.shuffle(all_files)
    selected_index = int(1 * len(all_files))

    selected_all_files = all_files[:selected_index]
    split_index = int(0.9 * len(selected_all_files))
    train_files_list = selected_all_files[:split_index]
    test_files_list = selected_all_files[split_index:]
    save_path = f'training_log/{args.name}/'
    os.makedirs(save_path, exist_ok=True)

    # record the file split for reproducibility
    file_save_path_all = os.path.join(save_path, 'selected_files_all.txt')
    file_save_path_train = os.path.join(save_path, 'selected_files_train.txt')
    file_save_path_val = os.path.join(save_path, 'selected_files_val.txt')
    with open(file_save_path_all, 'w') as file:
        for filepath in selected_all_files:
            file.write(filepath + '\n')
    with open(file_save_path_train, 'w') as file:
        for filepath in train_files_list:
            file.write(filepath + '\n')
    with open(file_save_path_val, 'w') as file:
        for filepath in test_files_list:
            file.write(filepath + '\n')

    train_set = InteractiveDrivingDataset(train_files_list)
    valid_set = InteractiveDrivingDataset(test_files_list)
    train_loader = DataLoader(train_set, batch_size=batch_size,
                              shuffle=True, num_workers=args.num_workers, drop_last=True)
    valid_loader = DataLoader(valid_set, batch_size=32,
                              shuffle=False, num_workers=args.num_workers, drop_last=True)
    logging.info("Dataset Prepared: {} train data, {} validation data\n".format(len(train_set), len(valid_set)))

    # training loop
    for epoch in range(train_epochs):
        logging.info(f"Epoch {epoch+1}/{train_epochs}")
        train_loss, train_metrics = train_epoch(epoch+1, train_loader, predictor, optimizer, log_path)
        val_loss, val_metrics = valid_epoch(epoch+1, valid_loader, predictor, log_path)

        # save to training log
        log = {'epoch': epoch+1, 'loss': train_loss, 'lr': optimizer.param_groups[0]['lr'], 'val-loss': val_loss,
               'train-predictorADE': train_metrics[0], 'train-predictorFDE': train_metrics[1],
               'val-predictorADE': val_metrics[0], 'val-predictorFDE': val_metrics[1]}

        if epoch == 0:
            with open(f'./training_log/{args.name}/train_log.csv', 'w') as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow(log.keys())
                writer.writerow(log.values())
        else:
            with open(f'./training_log/{args.name}/train_log.csv', 'a') as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow(log.values())

        # reduce learning rate
        scheduler.step()

        # save model at the end of the epoch
        torch.save(predictor.state_dict(), f'training_log/{args.name}/model_{epoch+1}.pth')
        logging.info(f"Model saved in training_log/{args.name}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Training')
    current_datetime = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    parser.add_argument('--name', type=str, help='log name', default=current_datetime)
    parser.add_argument('--train_set', type=str, help='path to the step-2 processed training set',
                        default='./data/waymo_processed_step_2')
    parser.add_argument('--valid_set', type=str, help='path to the validation set',
                        default='./data/waymo_processed_step_2')
    parser.add_argument('--seed', type=int, help='fix random seed', default=42)
    parser.add_argument("--num_workers", type=int, default=16, help="number of dataloader workers")
    parser.add_argument('--train_epochs', type=int, help='number of training epochs', default=20)
    parser.add_argument('--batch_size', type=int, help='batch size', default=64)
    parser.add_argument('--learning_rate', type=float, help='learning rate', default=2e-4)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--mode', type=str, default='MATS')   # TP or MATS
    parser.add_argument('--save_AB', action='store_true', default=False)
    args = parser.parse_args()
    model_training()
