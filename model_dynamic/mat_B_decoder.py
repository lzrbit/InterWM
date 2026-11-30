import torch
from torch import nn
from .mat_A_decoder import ScaledSigmoid


# Decodes the per-step control matrix B_t (size 4N x 2).
class DynamicsMatrixBDecoder(nn.Module):
    def __init__(self, N, T):
        super(DynamicsMatrixBDecoder, self).__init__()
        # Define a linear layer to transform the last dimension from 512 to T*4*2 (T = 50)
        
         # Output size is 50 * 4 * 2
        self.linear = nn.Sequential(
            nn.Linear(512, T * 4 * 2), 
            nn.ELU(),
            ScaledSigmoid()                    
        )
    def forward(self, x):
        B, M, N, _ = x.shape  # Extract dimensions
        
        # Apply linear transformation to the last dimension
        x = x.reshape(-1, 512)  # Flatten all dimensions except the last
        x = self.linear(x)  # Apply linear transformation

        # Reshape to the final output shape
        output = x.reshape(B, M, 50, N, 4, 2)  # Final shape: (B, 3, N, 50, 4, 2)

        return output.reshape(B, M, 50, 4*N,2)[:,:,:,-40:]