import torch
import torch.nn as nn

"""
Input: Graph
Output: tensor (N,1): h value for each drone (h>0 is safe)

2 numbers -> expand to 32 features -> sum over neighbors -> squeeze to 1 number (h)
"""

class BarrierNetwork(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()

        self.message_mlp = nn.Sequential(
            nn.Linear(2, hidden), #2->32
            nn.ReLU(),
            nn.Linear(hidden, hidden), #32->32
        )

        self.output_mlp = nn.Sequential(
            nn.Linear(hidden + 2, hidden), #32 summed messages + 2 numbers of the goal vector = 34 -> 32
            nn.ReLU(),
            nn.Linear(hidden, 1), #32 -> 1 (h)
        )

    def forward(self, g):
        #convert numpy arrays to tensors:
        edge = torch.as_tensor(g.edge_feature, dtype=torch.float32)  # (N, N, 2) 
        goal = torch.as_tensor(g.node_feature, dtype=torch.float32)  # (N, 2) 
        adj = torch.as_tensor(g.adjacent, dtype=torch.float32)   # (N, N) 

        # messages[i, j] = "what drone i learns from seeing drone j"
        #computes for every pair (including far away drones)
        messages = self.message_mlp(edge)   # (N, N, hidden)

        #sum messages over all neighbors j of i 
        #multiplying by the adj mask sets non-neighbors to 0
        summed = (messages * adj[:, :, None]).sum(dim=1)  # (N, hidden)

        #concat goal vector 
        #compute h for each drone
        features = torch.cat([summed, goal], dim=-1)  # (N, hidden+2)
        h = self.output_mlp(features)  # (N, 1)
        return h

