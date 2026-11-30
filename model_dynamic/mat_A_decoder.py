import torch
from torch import nn
import numpy as np


class ScaledSigmoid(nn.Module):
    def __init__(self):
        super(ScaledSigmoid, self).__init__()

    def forward(self, x):
        return 0.5 * (2 * torch.sigmoid(x) - 1)


# Decodes the per-step interaction transition matrix A_t (size 4N x 4N).
class DynamicsMatrixADecoder(nn.Module):
    def __init__(self, N, T, device='cuda'):
        super(DynamicsMatrixADecoder, self).__init__()
        self.device = device
        # Initialize a trainable weight matrix of shape (512, N, 512)
        self.weight_matrix = nn.Parameter(torch.ones(512, N, 512))  # torch.randn
        # Define a linear layer to transform the last dimension from 512 to T*4*4 (T = 50 in this case)
        self.linear = nn.Sequential(
                                    nn.Linear(512, 1024),
                                    nn.ELU(),
                                    nn.Linear(1024, T * 4 * 4),
                                    ScaledSigmoid() 
                                    )

    def create_transformation_matrix(self):
        # Time step for the transformation
        delta_t = 0.1
        # Initialize a 4x4 identity matrix
        transformation_matrix = np.identity(4)
        # Update the matrix for position changes based on velocity
        transformation_matrix[0, 2] = delta_t  # Update for x
        transformation_matrix[1, 3] = delta_t  # Update for y
        return torch.tensor(transformation_matrix, dtype=torch.float32)

    def forward(self, x):
        # x is of shape (B, 3, N, 512)
        B, M, N, _ = x.shape  # Extract dimensions

        # Transform the input data and apply linear layer
        mode_data_reshaped = x.reshape(-1, 512)
        transformed = torch.matmul(mode_data_reshaped, self.weight_matrix.reshape(512, -1))
        transformed = transformed.reshape(B, 3, N, N, 512)
        output = self.linear(transformed)

        # Reshape to get the output shape with T, 5, 5
        output = output.reshape(B, M, N, N, 50, 4, 4)

        # Create the transformation matrix
        trans_matrix = self.create_transformation_matrix().to(self.device)
        trans_matrix.requires_grad_(False)  # Set requires_grad to False

        # Prepare to replace diagonal blocks
        # Use broadcasting to expand trans_matrix to match the output shape
        trans_matrix_expanded = trans_matrix.unsqueeze(0).unsqueeze(0).unsqueeze(0).unsqueeze(0).expand(B, M, N, N, 50, -1, -1) 
        # Generate a mask for the diagonal
        mask = torch.eye(N, dtype=torch.bool, device=self.device).unsqueeze(0).unsqueeze(0).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).expand(B, M, -1, N, 50, 4, 4)

        # Replace diagonal blocks
        output = torch.where(mask, trans_matrix_expanded, output)

        # Permute to bring the agent dimensions next to the 5x5 blocks
        output = output.permute(0, 1, 4, 2, 5, 3, 6)
        # output shape after permute: [B, M, T, N, 5, N, 5]

        # Reshape to merge the last four dimensions into two dimensions
        final_output = output.reshape(B, M, 50, 4 * N, 4 * N)
        # final_output shape: [B, M, T, 4 * N, 4 * N]

        output_dynamic = torch.where(mask, trans_matrix_expanded, torch.zeros(B, M, N, N, 50, 4, 4).to(self.device))
        trans_matrix_dynamic = output_dynamic.permute(0, 1, 4, 2, 5, 3, 6)
        final_output_dynamic = trans_matrix_dynamic.reshape(B, M, 50, 4 * N, 4 * N)

        return final_output[:,:,:,-40:], final_output_dynamic[:,:,:,-40:]