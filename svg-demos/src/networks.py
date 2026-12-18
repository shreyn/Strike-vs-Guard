import torch
import torch.nn as nn

"""
Input: Graph
Output: tensor (N,1): h value for each drone (h>0 is safe)

2 numbers -> expand to 32 features -> sum over neighbors -> squeeze to 1 number (h)

The network only sees where the neighbours are, NOT the goal.
Safety depends on neighbours only (like h = 10 - p depends only on the wall).
If it could see the goal, it learns a cheat: drones always move toward their goal,
so "h grows as you near your goal" makes dot_h positive for free.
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
            nn.Linear(hidden, hidden), #32 summed messages -> 32 (no goal input)
            nn.ReLU(),
            nn.Linear(hidden, 1), #32 -> 1 (h)
        )

    def forward(self, g):
        #convert numpy arrays to tensors:
        edge = torch.as_tensor(g.edge_feature, dtype=torch.float32)  # (N, N, 2)
        adj = torch.as_tensor(g.adjacent, dtype=torch.float32)   # (N, N)

        # messages[i, j] = "what drone i learns from seeing drone j"
        #computes for every pair (including far away drones)
        messages = self.message_mlp(edge)   # (N, N, hidden)

        #sum messages over all neighbors j of i 
        #multiplying by the adj mask sets non-neighbors to 0
        summed = (messages * adj[:, :, None]).sum(dim=1)  # (N, hidden)

        #compute h for each drone from what it hears from its neighbours
        h = self.output_mlp(summed)  # (N, 1)
        return h

