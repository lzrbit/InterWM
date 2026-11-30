import torch
from torch import nn
import torch.nn.functional as F
from .mat_A_decoder import *
from .mat_B_decoder import *
from .update_decoder import *


# Interaction-aware dynamics decoder: predicts per-step (A, B) matrices and rolls
# out the joint multi-agent state x_{t+1} = A_t x_t + B_t u_t.
class InteractiveDynamicsDecoder(nn.Module):
    def __init__(self, args, future_steps):
        super(InteractiveDynamicsDecoder, self).__init__()
        self.args = args
        self._future_steps = future_steps
        self.decode = nn.Sequential(nn.Dropout(0.1), nn.Linear(512, 256), nn.ELU(), nn.Linear(256, future_steps*3))
        self.mats_A = DynamicsMatrixADecoder(11, 50)
        self.mats_B = DynamicsMatrixBDecoder(11, 50)

       
    def forward(self, agent_map, agent_agent, 
                current_state_ego,current_state_sur,
                 ego_future_control, 
                 ground_truth_sur, ground_truth_ego,
                 anneal_prob,
                log_path_test_AB,
                  epoch, batch_idx,
                prediction_assist = None):
        batch_size = agent_map.shape[0]
        # current_state_sur: B, N, F
        # current_state_ego: B, 1, F
        # neighbors  B, N, T=20, 9
        # ground_truth_sur ,32, 10. 50, 4 feature
        # ground_truth_ego  B, 1, 50, 5
        # ego_future_control B  1  50  2
        v_inte = torch.hypot(ground_truth_ego[:,:,:,3], ground_truth_ego[:,:,:,4]).unsqueeze(-1)

        # x  y  v heading
        ground_truth_ego_ = torch.cat((ground_truth_ego[:,:,:,:2],v_inte, ground_truth_ego[:,:,:,[2]] ),dim = -1)


        v_inte_x_0 = torch.hypot(current_state_ego[:,:,3], current_state_ego[:,:,4]).unsqueeze(-1)  # v_inte_x_0  B, 1, 1
        X_0_ego =  torch.cat((current_state_ego[:,:,:2],v_inte_x_0,current_state_ego[:,:,[2]] ),dim = -1)  # X_0_ego  B, 1, 4
        X_0_sur = current_state_sur[:,:,[0,1,3,4]].reshape(-1,40)  # B, 40

        X_0 = torch.cat((X_0_ego.reshape(-1,4),X_0_sur),dim = -1)  # X_0  B, 44 

        ground_truth_all = torch.cat((ground_truth_ego_, ground_truth_sur[:,:,:,[0,1,3,4]]),dim = 1)
        # feature B,3, N+1, 512.  features in multi modals
        feature = torch.cat([agent_map, agent_agent.unsqueeze(1).repeat(1, 3, 1, 1)], dim=-1)

        output_A, output_A_dynamic = self.mats_A(feature)   # A--->  B, M, T, 4N, 4(N+1)
        output_B = self.mats_B(feature)    # A--->  B, M, T, 4N, 2



        X_matrix_prediction_list = []
        A_mode_list = []
        B_mode_list = []
        for i in range(0,3):
            A_slice = output_A[:, i]
            B_slice = output_B[:, i]
            ground_truth_slice = ground_truth_sur[:, :, :, [0, 1, 3, 4]]
            X_matrix_prediction_, A_mode_, B_mode_ = update_X(self.args, output_A[:,i],
                                                                        output_B[:,i],
                                                                        ego_future_control, 
                                                                        X_0, 
                                                                        50, 
                                                                        ground_truth_all,
                                                                        anneal_prob,
                                                                        prediction_assist)
            X_matrix_prediction_list.append(X_matrix_prediction_)
            A_mode_list.append(A_mode_)
            B_mode_list.append(B_mode_)
        X_matrix_prediction =  torch.stack(X_matrix_prediction_list, dim=1)  # 32, 3, 50, 5
        A_mode_list = torch.stack(A_mode_list, dim=1)
        B_mode_list = torch.stack(B_mode_list, dim=1)

        surrd_pred_ = X_matrix_prediction.reshape(batch_size, 3, 50, 11, 4)    # 10 sur agent * 4 features at timestep t+1
        surrd_pred = surrd_pred_.permute(0,1,3,2,4)[:,:,:,:,[0,1]]   # 32, 3 modes, 10 sur agents, 50 steps, 2 features for loss calcul
        trajs = torch.reshape(surrd_pred, (-1, 3, 11, self._future_steps, 2))

        X_matrix_dynamic_prediction_list = []
        for i in range(0,3):
            X_matrix_dynamic_prediction_ = update_X_dynamic(self.args,output_A_dynamic[:,i],
                                                            output_B[:,i],
                                                            ego_future_control, X_0, 50, 
                                                            ground_truth_all,
                                                            anneal_prob)
            X_matrix_dynamic_prediction_list.append(X_matrix_dynamic_prediction_)
        
        X_matrix_dynamic_prediction =  torch.stack(X_matrix_dynamic_prediction_list, dim=1)  # 32, 3, 50, 5
        surrd_dynamic_pred_ = X_matrix_dynamic_prediction.reshape(batch_size, 3, 50, 11, 4)    # 10 sur agent * 4 features at timestep t+1
        surrd_dynamic_pred = surrd_dynamic_pred_.permute(0,1,3,2,4)[:,:,:,:,[0,1]]   # 32, 3 modes, 10 sur agents, 50 steps, 2 features for loss calcul
        # trajs_dynamic = torch.stack([self.transform(surrd_dynamic_pred[:, i, j], current_state[:, j]) for i in range(3) for j in range(10)], dim=1)
        trajs_dynamic = torch.reshape(surrd_dynamic_pred, (-1, 3, 11, self._future_steps, 2))
        return trajs, trajs_dynamic, (A_mode_list, B_mode_list)



