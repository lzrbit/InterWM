import torch
import random


def create_A_ego(args, X_t):
    batch_size = X_t.shape[0]
    # X_t  B, 44

    # Time step for the transformation
    delta_t = 0.1
    # Initialize a 4x4 identity matrix
    transformation_matrix = torch.eye(4).unsqueeze(0).repeat(batch_size, 1, 1).to(args.device)
    # Update the matrix for position changes based on velocity
    transformation_matrix[:, 0, 2] = delta_t*torch.cos(X_t[:,3])  
    transformation_matrix[:, 1, 2] = delta_t*torch.sin(X_t[:,3])  
    return transformation_matrix   # B, 4, 4


def create_B_ego(args, X_t):
    batch_size = X_t.shape[0]
    # X_t  B, 44
    delta_t = 0.1
    transformation_matrix = torch.zeros(4,2).unsqueeze(0).repeat(batch_size, 1, 1).to(args.device)
    
    transformation_matrix[:, 2, 0] = delta_t  
    transformation_matrix[:, 3, 1] = delta_t   
    return transformation_matrix   # B, 4, 2

def update_X(args, A, B, U, X_0, T, ground_truth_all, probability = 0.5, prediction_assist=None):

    batch_size = ground_truth_all.shape[0]
    # Initialize X_t with X_0
    # ground_truth_all ,B, 11, 50, 4 feature
    gt_ = ground_truth_all.permute(0,2,1,3)  # B, 50, 11, 4
    gt = gt_.reshape(batch_size, 50, -1)  # B, 50, 40
    
    # A: B, T=50, 40 ,40
    # B: B, T=50 ,40 ,2
    # U: B, T=50 ,2
    # X_0: B, 40
    # X_t: B, 40
    # T: 50

    # Store the results for each timestep (optional)
    X_all_timesteps = []
    A_t_list = []
    B_t_list = []
    for t in range(T):
        if t==0:
            X_t = X_0
        else:
            random_value = random.random()
            if random_value < probability:
                X_t = X_t_plus_1  # B,44
            else:
                X_t = gt[:, t-1, :]  # B,44


        A_ = A[:, t]    # A_   (B, 40, 44)
        B_ = B[:, t]    # B_   (B,40 ,2 )


        # expend A  from  (B, 40, 44) to  (B, 44, 44) 
        A_ego_motion = create_A_ego(args, X_t)  # B, 4, 4
        A_ego_zero = torch.zeros(batch_size, 4, 40).to(args.device)  # B, 4, 40
        A_ego = torch.cat((A_ego_motion, A_ego_zero),dim = -1)  # B, 4, 44
        # print(A_ego.requires_grad)
        # A_ego.requires_grad_(False) 
        A_t = torch.cat((A_ego, A_),dim = 1)  # (B, 44, 44)

        B_ego = create_B_ego(args, X_t) 
        B_t = torch.cat((B_ego, B_),dim = 1)

        A_t = A_t.double()
        A_t_list.append(A_t)
        X_t = X_t.double()
        B_t = B_t.double()
        B_t_list.append(B_t)
        U = U.double()
        # Update X_t for the next timestep
        #   (B,44, 1 )        (B, 44, 44) X (B, 44, 1)  +  (B,44 ,2 ) X (B, 2,1)
        X_t_plus_1 = torch.matmul(A_t, X_t.unsqueeze(-1)) + torch.matmul(B_t, U[:, t].unsqueeze(-1))
        X_t_plus_1[:,3] = torch.fmod(X_t_plus_1[:,3], 2*torch.pi)

        X_t_plus_1 = X_t_plus_1.squeeze(-1)  # Remove the extra dimension   # B,44

        X_all_timesteps.append(X_t_plus_1)
    X_combined = torch.stack(X_all_timesteps, dim=1)
    A_t_all_ts = torch.stack(A_t_list, dim=1)
    B_t_all_ts = torch.stack(B_t_list, dim=1)
    return X_combined, A_t_all_ts, B_t_all_ts   # B, T, NF



def update_X_dynamic(args, A, B, U, X_0, T, ground_truth_sur, probability = 0.5):
    # Initialize X_t with X_0
    # ground_truth_sur ,B, 10, 50, 5 feature
    batch_size = ground_truth_sur.shape[0]

    gt_ = ground_truth_sur.permute(0,2,1,3)  # B, 50, 10, 5
    gt = gt_.reshape(batch_size,50,-1)
    
    # A: B, T=50, 50 ,50
    # B: B, T=50 ,50 ,2
    # U: B, T=50 ,2
    # X_0: B, 50
    # X_t: B, 50
    # T: 50

    # Store the results for each timestep (optional)
    X_all_timesteps = []
    
    for t in range(T):
        if t==0:
            X_t = X_0
        else:
            random_value = random.random()
            if random_value < probability:
                X_t = X_t_plus_1  # B,44
            else:
                X_t = gt[:, t-1, :]  # B,44


        A_ = A[:, t]    # A_   (B, 40, 44)
        B_ = B[:, t]    # B_   (B,40 ,2 )


        # expend A  from  (B, 40, 44) to  (B, 44, 44) 
        A_ego_motion = create_A_ego(args, X_t)  # B, 4, 4
        A_ego_zero = torch.zeros(batch_size, 4, 40).to(args.device)  # B, 4, 40
        A_ego = torch.cat((A_ego_motion, A_ego_zero),dim = -1)  # B, 4, 44

        A_ego.requires_grad_(False) 
        A_t = torch.cat((A_ego, A_),dim = 1)  # (B, 44, 44)

        B_ego = create_B_ego(args, X_t) 
        B_t = torch.cat((B_ego, B_),dim = 1)

        # Update X_t for the next timestep
        #   (B,44, 1 )        (B, 44, 44) X (B, 44, 1) 
        X_t_plus_1 = torch.matmul(A_t, X_t.unsqueeze(-1)) 
        X_t_plus_1[:,3] = torch.fmod(X_t_plus_1[:,3], 2*torch.pi)

        X_t_plus_1 = X_t_plus_1.squeeze(-1)  # Remove the extra dimension   # B,44

        # Store the result (optional)
        X_all_timesteps.append(X_t_plus_1)
    X_combined = torch.stack(X_all_timesteps, dim=1)
    return X_combined   # B, T, NF