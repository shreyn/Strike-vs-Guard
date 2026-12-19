"""The teacher: for each drone, the command CLOSEST to go-to-goal that still obeys the barrier rule.

The rule (your notes):   dot_h + alpha * h  >=  0

h of drone i only depends on the arrows e_ij = p_j - p_i to its neighbours, and
    d(e_ij)/dt = u_j - u_i          (single integrator: position changes by the command)
so, by the chain rule,
    dot_h_i = sum_j  (dh_i/de_ij) . (u_j - u_i)

Let  grad_ij = dh_i/de_ij  (a 2-number arrow; PyTorch computes it for us).
Hold the neighbours' commands u_j fixed and look only at my own u_i. The rule becomes
    a . u_i  >=  b          with   a = -sum_j grad_ij
                                   b = -( sum_j grad_ij . u_j  +  alpha * h_i )
That is ONE straight-line condition on my command (like your wall example u <= alpha*(10 - p), but in 2D).

Closest command that obeys it:
    - go-to-goal already obeys it  -> keep it
    - otherwise                    -> slide it the shortest way onto the line:
                                      u = nominal + (b - a.nominal) / |a|^2 * a
Finally cap the speed at v_max.
"""
import numpy as np
import torch

from graph import Graph


def barrier_gradient(h_net, g):
    """Returns (h, grad):  h (N,),  grad[i, j] = dh_i / de_ij  (N, N, 2).  Both detached."""
    edge = torch.as_tensor(g.edge_feature, dtype=torch.float32).clone().requires_grad_(True)
    g_t = Graph(g.adjacent, edge, g.node_feature)
    h = h_net(g_t).squeeze(1)                       # (N,)
    # h_k only reads row k of `edge`, so the gradient of the SUM wrt edge[i, j] is exactly dh_i/de_ij
    (grad,) = torch.autograd.grad(h.sum(), edge)
    return h.detach(), grad.detach()


def teacher_commands(h_net, g, nominal, u_neighbors, alpha, v_max):
    """nominal, u_neighbors: (N, 2) torch tensors. Returns the teacher's command for every drone, (N, 2)."""
    h, grad = barrier_gradient(h_net, g)
    adj = torch.as_tensor(g.adjacent, dtype=torch.float32)
    grad = grad * adj[:, :, None]                   # neighbours only

    a = -grad.sum(dim=1)                                                # (N, 2)
    b = -((grad * u_neighbors[None, :, :]).sum(dim=(1, 2)) + alpha * h)  # (N,)

    slack = (a * nominal).sum(dim=1) - b            # >= 0  means go-to-goal already obeys the rule
    a_sq = (a * a).sum(dim=1).clamp(min=1e-9)
    shift = torch.relu(-slack) / a_sq               # 0 where nominal is fine
    u = nominal + shift[:, None] * a

    speed = torch.linalg.norm(u, dim=1, keepdim=True)
    return u * torch.clamp(v_max / (speed + 1e-9), max=1.0)


if __name__ == "__main__":
    import torch.nn as nn

    class TrueH(nn.Module):
        """Stand-in for the network: the exact formula h = |e|^2 - (2r)^2 (one neighbour)."""
        def __init__(self, r): super().__init__(); self.r2 = (2 * r) ** 2
        def forward(self, g):
            e = torch.as_tensor(g.edge_feature, dtype=torch.float32)
            adj = torch.as_tensor(g.adjacent, dtype=torch.float32)
            return (((e ** 2).sum(-1) - self.r2) * adj).sum(dim=1, keepdim=True)

    from graph import build_graph
    r, alpha = 0.3, 1.0
    # hand check: drone 0 at (0,0), drone 1 at (1,0) flying toward it at (-1,0). Drone 0 wants (1,0).
    p = np.array([[0.0, 0.0], [1.0, 0.0]])
    g = build_graph(p, np.array([[5.0, 0.0], [-5.0, 0.0]]), R=2.0)
    nominal = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
    u = teacher_commands(TrueH(r), g, nominal, nominal, alpha, v_max=1.0)
    # h = 1 - 0.36 = 0.64 ; rule: 2*(-1 - u0x) + 0.64 >= 0  ->  u0x <= -0.68
    print("teacher u0 =", u[0].tolist(), " (hand calculation: x = -0.68, y = 0)")
    assert abs(u[0, 0].item() + 0.68) < 1e-4 and abs(u[0, 1].item()) < 1e-6
    # far apart: nothing to fix
    g2 = build_graph(np.array([[0.0, 0.0], [5.0, 0.0]]), np.array([[5.0, 0.0], [0.0, 0.0]]), R=2.0)
    u2 = teacher_commands(TrueH(r), g2, nominal, nominal, alpha, 1.0)
    assert torch.allclose(u2, nominal)
    print("teacher tests passed")
