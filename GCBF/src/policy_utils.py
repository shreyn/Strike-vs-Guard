"""
Helpers for using the policy network

- command: policy output with speed capped at v_max
- policy_controller: wraps the policy as controller(p, goals) -> numpy, so rollout() can fly it
- next_graph: graph one step later, differentiable w.r.t. u
"""
import numpy as np
import torch

from graph import Graph, build_graph
from networks import PolicyNetwork
from sim import go_to_goal

#policy command with speed cap (v_max)
def command(policy, g, nominal, v_max):
    u = policy(g, nominal)
    speed = torch.linalg.norm(u, dim=1, keepdim=True)
    return u * torch.clamp(v_max / (speed + 1e-9), max=1.0)

#wrap policy as controller(p,goals) -> numpy velo (for rollout)
def policy_controller(policy, R, v_max):
    def controller(p, goals):
        with torch.no_grad():
            g = build_graph(p, goals, R)
            nominal = torch.as_tensor(go_to_goal(p, goals, v_max), dtype=torch.float32)
            return command(policy, g, nominal, v_max).numpy().astype(float)
    return controller


# NOT USED in the final setup (only joint training of h needed it; it didn't work well).
#Graph one step later, built so that gradients flow from h_next back into u
def next_graph(g, p_next, goals, u, dt, R):
    edge = torch.as_tensor(g.edge_feature, dtype=torch.float32)
    edge_next = edge + (u[None, :, :] - u[:, None, :]) * dt
    g_np = build_graph(p_next, goals, R)
    return Graph(g_np.adjacent, edge_next, g_np.node_feature)
