"""Shared helpers for demos 03 and 04: load (or train) the model, fly a controller, build the controllers.

Not a demo itself. Run the demos from anywhere:  .venv/bin/python demos/03_results.py
"""
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from graph import build_graph
from networks import AttentionBarrierNetwork, AttentionPolicyNetwork
from policy_utils import policy_controller
from rollout import min_distance
from sim import go_to_goal
from teacher import teacher_commands

OUT = ROOT / "outputs"
CKPT = OUT / "checkpoints"
OUT.mkdir(exist_ok=True)

CFG = dict(N=4, box=(0, 3, 0, 3), R=2.0, r=0.3)       # same setting the model was trained in
ALPHA, V_MAX, DT = 1.0, 1.0, 0.02
R_DRONE = CFG["r"]
COLORS = ["#1f77b4", "#d95f02", "#1b9e77", "#9467bd"]  # one colour per drone


def load_or_train(seed=0):
    """Returns (h_net, policy). Trains and saves them (a few minutes) if there is no checkpoint yet."""
    path = CKPT / f"policy_seed{seed}_a{ALPHA}.pt"
    h_net, policy = AttentionBarrierNetwork(), AttentionPolicyNetwork()
    if path.exists():
        ck = torch.load(path)
        h_net.load_state_dict(ck["h"]); policy.load_state_dict(ck["policy"])
    else:
        from train import train
        from train_policy import train_policy
        print("no checkpoint, training (a few minutes)...")
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        h_net = train(iters=3000, v_max=V_MAX, dt=DT, alpha=ALPHA, margin=0.2, net=AttentionBarrierNetwork(), **CFG)
        policy = train_policy(h_net, iters=3000, freeze_h=True, v_max=V_MAX, dt=DT, alpha=ALPHA, verbose=False, **CFG)
        CKPT.mkdir(parents=True, exist_ok=True)
        torch.save({"h": h_net.state_dict(), "policy": policy.state_dict()}, path)
    return h_net.eval(), policy.eval()


def learned_controller(policy):
    return policy_controller(policy, CFG["R"], V_MAX)


def teacher_controller(h_net):
    """The teacher itself (learned h + closed-form projection), as controller(p, goals)."""
    def controller(p, goals):
        g = build_graph(p, goals, CFG["R"])
        nom = torch.as_tensor(go_to_goal(p, goals, V_MAX), dtype=torch.float32)
        return teacher_commands(h_net, g, nom, nom, ALPHA, V_MAX).numpy().astype(float)
    return controller


def fly(controller, p0, goals, T_sec=10.0):
    """Fly one episode. Returns positions, shape (steps + 1, N, 2)."""
    p = np.array(p0, float)
    traj = [p.copy()]
    for _ in range(int(T_sec / DT)):
        p = p + controller(p, goals) * DT
        traj.append(p.copy())
    return np.array(traj)


def gap_over_time(traj):
    """Smallest distance between any two drones, at every step."""
    return np.array([min_distance(p).min() for p in traj])
