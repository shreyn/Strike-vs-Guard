"""Tiny helpers shared by the demos: a T0 (single-integrator) simulator loop."""
from __future__ import annotations

import numpy as np

from lab_imports import cbf_filter


def go_to_goal(p: np.ndarray, goals: np.ndarray, v_max: float,
               slow_radius: float = 0.5) -> np.ndarray:
    """Nominal controller: head straight for the goal, easing off when close."""
    d = goals - p
    dist = np.linalg.norm(d, axis=1, keepdims=True)
    speed = v_max * np.minimum(1.0, dist / slow_radius)
    return speed * d / np.maximum(dist, 1e-9)


def simulate(p0, goals, *, use_cbf: bool, r: float, v_max: float,
             alpha: float = 2.5, dt: float = 0.02, T: float = 12.0):
    """Run T0 dynamics p_dot = v. Returns positions (steps+1, N, D) and the
    number of steps where the filter changed at least one command."""
    p = np.array(p0, dtype=float)
    goals = np.asarray(goals, dtype=float)
    traj = [p.copy()]
    corrected_steps = 0
    for _ in range(int(T / dt)):
        v = go_to_goal(p, goals, v_max)
        if use_cbf:
            res = cbf_filter.filter_velocities(v, p, r, v_max, alpha=alpha)
            v = res.velocities
            corrected_steps += int(res.corrected.any())
        p = p + v * dt          # single integrator: p_dot = v
        traj.append(p.copy())
    return np.array(traj), corrected_steps


def pair_gap(traj: np.ndarray, i: int = 0, j: int = 1) -> np.ndarray:
    """Center-to-center distance between drones i and j over time."""
    return np.linalg.norm(traj[:, i] - traj[:, j], axis=1)
