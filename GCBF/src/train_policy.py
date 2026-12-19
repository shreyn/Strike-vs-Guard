"""
The policy copies the teacher, but with h frozen.
The policy sees each neighbor's go-to-goal arrow (how hard I must brake depends on where a neighbor is heading)

Each step: random scenes -> teacher command (closest to go-to-goal that obeys the rule, using h) -> loss = |policy - teacher|^2.

Note: JOINT TRAINING (freeze_h=False, h and policy together) is still in here but NOT USED: 
- h drifted and results varied wildly by seed.
"""
import random
from pathlib import Path

import numpy as np
import torch

from graph import build_graph
from data import sample_positions
from networks import AttentionPolicyNetwork
from rollout import make_labels_rollout
from sim import go_to_goal
from policy_utils import command, policy_controller, next_graph
from teacher import teacher_commands


def sample_scene(N, box, anti_frac=0.25):
    side = np.random.uniform(1.2, box[1] - box[0])
    p = sample_positions(N, (0, side, 0, side))
    goals = sample_positions(N, (0, side, 0, side))
    if np.random.rand() < anti_frac:
        ang = 2 * np.pi * np.arange(N) / N + np.random.uniform(0, 6.3) + np.random.normal(0, 0.1, N)
        p = np.random.uniform(0.8, 1.6) * np.stack([np.cos(ang), np.sin(ang)], axis=1) + 1.5
        goals = 3.0 - p
    return p, goals


def train_policy(h_net, iters, N, box, R, r, v_max, dt, alpha,   # T_roll, dt_roll, gamma, lr_h: joint only
               T_roll=50, dt_roll=0.04, w_ctrl=1.0, gamma=0.02, lr_h=1e-3, lr_policy=3e-3, ctrl_batch=16,
               rule_grad_to_policy=False, freeze_h=False,  # freeze_h=True is what is used. rule_grad_to_policy: joint only
               log_every=200, verbose=True):
    policy = AttentionPolicyNetwork()
    opt = torch.optim.Adam([{"params": h_net.parameters(), "lr": lr_h}, {"params": policy.parameters(), "lr": lr_policy}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters) 
    controller = policy_controller(policy, R, v_max)

    for i in range(iters):
        points, goals = sample_scene(N, box)
        g = build_graph(points, goals, R)

        if not freeze_h:  #joint only
            labels = torch.as_tensor(make_labels_rollout(points, goals, controller, T_roll, dt_roll, r),
                                     dtype=torch.float32)
            safe, unsafe = labels == 1, labels == -1

            nominal = torch.as_tensor(go_to_goal(points, goals, v_max), dtype=torch.float32)
            u = command(policy, g, nominal, v_max)  # has gradient (policy)

            # h now and one step later, moving with the policy's command
            h_now = h_net(g).squeeze(1)
            u_move = u if rule_grad_to_policy else u.detach()
            p_next = points + u.detach().numpy().astype(float) * dt
            g_next = next_graph(g, p_next, goals, u_move, dt, R)
            h_next = h_net(g_next).squeeze(1)
            dot_h = (h_next - h_now) / dt

        ctrl = 0
        for _ in range(ctrl_batch):
            pc, gc = sample_scene(N, box)
            g_c = build_graph(pc, gc, R)
            nom_c = torch.as_tensor(go_to_goal(pc, gc, v_max), dtype=torch.float32)
            u_c = command(policy, g_c, nom_c, v_max)
            target = teacher_commands(h_net, g_c, nom_c, nom_c, alpha, v_max)
            ctrl = ctrl + ((u_c - target) ** 2).sum(dim=1).mean()
        ctrl = ctrl / ctrl_batch

        loss = w_ctrl * ctrl
        if not freeze_h:   # joint only: h losses
            if safe.any():
                loss = loss + torch.relu(gamma - h_now[safe]).mean()
                loss = loss + torch.relu(-(dot_h + alpha * h_now))[safe].mean()
            if unsafe.any():
                loss = loss + torch.relu(h_now[unsafe] + gamma).mean()

        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

        if verbose and i % log_every == 0:
            print(f"Step {i}: loss {loss.item():.4f}  |u-teacher|^2 {ctrl.item():.4f}  "
                  f"safe {'(h frozen)' if freeze_h else ''}")
    return policy


if __name__ == "__main__":
    import sys
    from train import train, accuracy
    from networks import AttentionBarrierNetwork
    from evaluate import evaluate, random_scenes, antipodal_scenes, baselines

    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    joint_iters = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
    alpha = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    cfg = dict(N=4, box=(0, 3, 0, 3), R=2.0, r=0.3)
    print("A) train h with the lab filter, then freeze it")
    h_net = train(iters=3000, v_max=1.0, dt=0.02, alpha=alpha, margin=0.2,
                  net=AttentionBarrierNetwork(), **cfg)
    print("B) h frozen, policy copies the teacher")
    policy = train_policy(h_net, iters=joint_iters, freeze_h=True, v_max=1.0, dt=0.02, alpha=alpha, **cfg)

    rng = np.random.default_rng(123)
    ctrl = policy_controller(policy, cfg["R"], 1.0)
    for name, c in baselines(cfg["r"]).items():
        print(f"{name:27s} random:", evaluate(c, random_scenes(60, 4, 3.0, np.random.default_rng(123), cfg["r"]), cfg["r"]))
    def teacher_controller(p, goals):                      # the teacher itself (h + closed form), for comparison
        g = build_graph(p, goals, cfg["R"]); nom = torch.as_tensor(go_to_goal(p, goals, 1.0), dtype=torch.float32)
        return teacher_commands(h_net, g, nom, nom, alpha, 1.0).numpy().astype(float)
    print("teacher (h only), random :", evaluate(teacher_controller, random_scenes(60, 4, 3.0, np.random.default_rng(123), cfg["r"]), cfg["r"]))
    print("teacher (h only), antipod:", evaluate(teacher_controller, antipodal_scenes(60, 4, 1.5, np.random.default_rng(123)), cfg["r"]))
    print("learned policy, random   :", evaluate(ctrl, random_scenes(60, 4, 3.0, rng, cfg["r"]), cfg["r"]))
    print("learned policy, antipodal:", evaluate(ctrl, antipodal_scenes(60, 4, 1.5, rng), cfg["r"]))
    ckpt = Path(__file__).resolve().parents[1] / "outputs" / "checkpoints"
    ckpt.mkdir(parents=True, exist_ok=True)
    torch.save({"h": h_net.state_dict(), "policy": policy.state_dict()}, ckpt / f"policy_seed{seed}_a{alpha}.pt")
