import matplotlib.pyplot as plt
import random
import torch
import numpy as np
import os

def visualize_trajectories(prediction, ground_truth, 
                           predictions_dynamic, 
                           epoch, batch, weights_sur_gt, weights_sur_pred, save_path,
                           in_training = 'True'):
    prediction = prediction * weights_sur_pred
    ground_truth = ground_truth * weights_sur_gt
    # predictions_dynamic = predictions_dynamic* weights_sur_pred

    # Convert to numpy arrays if they are tensors
    if isinstance(prediction, torch.Tensor):
        prediction = prediction.cpu().detach().numpy()
    if isinstance(ground_truth, torch.Tensor):
        ground_truth = ground_truth.cpu().detach().numpy()
    if isinstance(predictions_dynamic, torch.Tensor):
        predictions_dynamic = predictions_dynamic.cpu().detach().numpy()
    
    # Randomly select one sample from the batch
    batch_index = random.randint(0, prediction.shape[0] - 1)
    selected_pred = prediction[batch_index]
    selected_gt = ground_truth[batch_index]
    selected_pred_dynamic = predictions_dynamic[batch_index]   


    # Define a list of colors for plotting
    colors = plt.cm.jet(np.linspace(0, 1, selected_pred.shape[0]))

    # Plotting
    plt.figure(figsize=(10, 6))
    for agent_index in range(selected_pred.shape[0]):
        color = colors[agent_index]

        # Extract x, y coordinates for both prediction and ground truth
        pred_traj = selected_pred[agent_index, :, :2]  # first two columns are x, y
        gt_traj = selected_gt[agent_index, :, :2]    # first two columns are x, y
        pred_traj_dynamic = selected_pred_dynamic[agent_index, :, :2]  # first two columns are x, y
        # Filter out points where x=0 and y=0
        pred_traj_dynamic = pred_traj_dynamic[~np.all(pred_traj_dynamic == 0, axis=1)]
        pred_traj = pred_traj[~np.all(pred_traj == 0, axis=1)]
        gt_traj = gt_traj[~np.all(gt_traj == 0, axis=1)]
        

        # Plot trajectories
        if len(gt_traj) > 0:
            plt.plot(gt_traj[:, 0], gt_traj[:, 1], color=color, label=f'Agent {agent_index} Ground Truth')
            if len(gt_traj) > 0:
                plt.scatter(gt_traj[0, 0], gt_traj[0, 1], color=color, marker='>', s=50) # First point of ground truth
            if agent_index == 0:
                plt.text(gt_traj[0, 0], gt_traj[0, 1], 'Ego Car', fontsize=9, ha='right', va='bottom')
        if len(pred_traj) > 0:  # dash line for prediction
            plt.plot(pred_traj[:, 0], pred_traj[:, 1], linestyle='--', color=color, label=f'Agent {agent_index} Prediction')
            if len(pred_traj) > 0:
                plt.scatter(pred_traj[0, 0], pred_traj[0, 1], color=color, marker='*', s=50)  # First point of prediction



        if len(pred_traj_dynamic) > 0:
            plt.plot(pred_traj_dynamic[:, 0], pred_traj_dynamic[:, 1], linestyle=':', color=color, 
                                                                        marker='o',  # Choose your desired marker shape
                                                                        markersize=3,  # Set the size of the markers
                                                                        label=f'Agent {agent_index} dynamic Prediction')
            if len(pred_traj_dynamic) > 0:
                plt.scatter(pred_traj_dynamic[0, 0], pred_traj_dynamic[0, 1], color=color, marker='o', s=50)  # First point of prediction
    
    
    # plt.legend()
    plt.title(f"Trajectories for Epoch {epoch}, Batch {batch}")
    plt.xlabel("X coordinate")
    plt.ylabel("Y coordinate")


    # Save plot
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    if in_training:
        filename = f"Epoch_{epoch}_Train_batch_{batch}.png"
    if in_training=='False':
        filename = f"Epoch_{epoch}_Val_batch_{batch}.png"
    plt.savefig(os.path.join(save_path, filename))
    plt.close()
