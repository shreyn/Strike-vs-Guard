import torch
import torch.nn as nn

# FIRST VERSION (sum over neighbours)
# replaced by AttentionBarrierNetwork below: a plain sum can't focus on the nearest neighbor
"""
Outputs h value for each drone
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


"""
Barrier network with ATTENTION
Every neighbour gets a weight that is learned (softmax) and we take a weighted average
"""
class AttentionBarrierNetwork(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.message_mlp = nn.Sequential(nn.Linear(2, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.score = nn.Linear(hidden, 1)
        self.value = nn.Linear(hidden, hidden)
        self.output_mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, g):
        edge = torch.as_tensor(g.edge_feature, dtype=torch.float32) 
        adj = torch.as_tensor(g.adjacent, dtype=torch.float32)

        q = self.message_mlp(edge)              
        scores = self.score(q).squeeze(-1)
        scores = scores.masked_fill(adj == 0, -1e9) #non-neighbours get no attention
        weights = torch.softmax(scores, dim=1) * adj # no neighbors => all zero
        summed = (weights[:, :, None] * self.value(q)).sum(dim=1) 
        return self.output_mlp(summed)


# FIRST VERSION (sum, sees only where neighbors are)
# replaced by AttentionPolicyNetwork (below)
""" 
Policy: reads graph, gives each drone a command = go-to-goal + learned correction
pi(z_i) = pi_nom(x_i) + pi_NN(z_i))

Same as BarrierNetwork, with three differences:
    1. outputs 2 numbers (a velocity change), not 1
    2. it DOES see the goal arrow
    3. a drone with no neighbours gets exactly zero correction
"""
class PolicyNetwork(nn.Module):
    def __init__(self, hidden=32, zero_init=True):
        super().__init__()

        self.message_mlp = nn.Sequential(
            nn.Linear(2, hidden),  #arrow to a neighbour: 2 -> 32
            nn.ReLU(),
            nn.Linear(hidden, hidden),
        )
        self.output_mlp = nn.Sequential(
            nn.Linear(hidden+2, hidden), #32 summed messages + 2 goal numbers = 34 -> 32
            nn.ReLU(),
            nn.Linear(hidden, 2),  #32 -> 2 (the correction: (x,y))
        )

        #start as plain go-to-goal: make the last layer output exactly 0 at the start.
        if zero_init:
            nn.init.zeros_(self.output_mlp[-1].weight)
            nn.init.zeros_(self.output_mlp[-1].bias)

    def forward(self, g, nominal):
        edge = torch.as_tensor(g.edge_feature, dtype=torch.float32)
        goal = torch.as_tensor(g.node_feature, dtype=torch.float32) #arrow to my goal
        adj = torch.as_tensor(g.adjacent, dtype=torch.float32)

        messages = self.message_mlp(edge)  
        summed = (messages * adj[:, :, None]).sum(dim=1) #neighbors only

        features = torch.cat([summed, goal], dim=-1)  # (N, hidden+2)
        correction = self.output_mlp(features)   # (N, 2)

        #A drone with no neighbours has summed = 0, but the output layer's bias would still give a constant nonzero correction.
        #Switch it off: has_neighbor is 1/0 per drone
        has_neighbor = (adj.sum(dim=1) > 0).float()
        correction = correction * has_neighbor[:, None]  # (N, 2) * (N, 1)

        return nominal + correction  # (N, 2) the command


"""
Policy with ATTENTION: same as PolicyNetwork, but
  1. neighbours' messages are combined with learned softmax weights
  2. each message also contains the neighbors's go-to-goal command
"""
class AttentionPolicyNetwork(nn.Module):
    def __init__(self, hidden=32, zero_init=True):
        super().__init__()
        self.message_mlp = nn.Sequential(nn.Linear(4, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())  # 4 = arrow to j (2) + j's nominal command (2)
        self.score = nn.Linear(hidden, 1)
        self.value = nn.Linear(hidden, hidden)
        self.output_mlp = nn.Sequential(nn.Linear(hidden + 2, hidden), nn.ReLU(), nn.Linear(hidden, 2))
        if zero_init:
            nn.init.zeros_(self.output_mlp[-1].weight)
            nn.init.zeros_(self.output_mlp[-1].bias)

    def forward(self, g, nominal):
        edge = torch.as_tensor(g.edge_feature, dtype=torch.float32)
        goal = torch.as_tensor(g.node_feature, dtype=torch.float32)
        adj = torch.as_tensor(g.adjacent, dtype=torch.float32)

        nominal_j = nominal[None, :, :].expand(edge.shape[0], -1, -1) 
        q = self.message_mlp(torch.cat([edge, nominal_j], dim=-1))
        scores = self.score(q).squeeze(-1).masked_fill(adj == 0, -1e9)
        weights = torch.softmax(scores, dim=1) * adj
        summed = (weights[:, :, None] * self.value(q)).sum(dim=1)

        correction = self.output_mlp(torch.cat([summed, goal], dim=-1))
        has_neighbor = (adj.sum(dim=1) > 0).float()
        return nominal + correction * has_neighbor[:, None]

