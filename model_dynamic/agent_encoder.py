import torch
from torch import nn
import torch.nn.functional as F


# Agent history encoder
class AgentEncoder(nn.Module):
    def __init__(self):
        super(AgentEncoder, self).__init__()
        self.motion = nn.LSTM(8, 256, 2, batch_first=True)

    def forward(self, inputs):
        traj, _ = self.motion(inputs[:, :, :8])
        output = traj[:, -1]

        return output

# ego agent future encoder
class EgoFutureEncoder(nn.Module):
    def __init__(self):
        super(EgoFutureEncoder, self).__init__()
        self.motion = nn.LSTM(2, 256, 2, batch_first=True)

    def forward(self, inputs):
        traj, _ = self.motion(inputs[:, :, :8])
        output = traj[:, -1]
        return output