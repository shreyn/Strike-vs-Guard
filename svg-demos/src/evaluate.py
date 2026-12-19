"""Judge a controller by what actually happens: fly whole episodes and count.

controller(p, goals) -> (N, 2) velocities. Works for go-to-goal, the lab filter, or the learned policy.
"""
import numpy as np

from rollout import min_distance
from sim import go_to_goal
from lab_imports import cbf_filter


def run_episode(controller, p0, goals, r, dt=0.02, T_sec=12.0):
    """Fly one episode. Returns (smallest gap between any two drones, final distance of each drone to its goal)."""
    p = np.array(p0, dtype=float)
    smallest = np.inf
    for _ in range(int(T_sec / dt)):
        p = p + controller(p, goals) * dt
        smallest = min(smallest, min_distance(p).min())
    return smallest, np.linalg.norm(goals - p, axis=1)


def random_scenes(n, N, box_side, rng, r):
    """Random starts and goals. Starts that already overlap are skipped: no controller can fix those,
    and counting them as 'collisions' would hide what we want to measure (avoidance)."""
    made = 0
    while made < n:
        p, goals = rng.uniform(0, box_side, (N, 2)), rng.uniform(0, box_side, (N, 2))
        if min_distance(p).min() >= 2 * r + 0.05:
            made += 1
            yield p, goals


def antipodal_scenes(n, N, radius, rng):
    """Drones on a circle, each heading to the opposite point: everyone meets in the middle (hard)."""
    for _ in range(n):
        ang = 2 * np.pi * np.arange(N) / N + rng.uniform(0, 2 * np.pi) + rng.normal(0, 0.05, N)
        p = radius * np.stack([np.cos(ang), np.sin(ang)], axis=1) + 1.5
        yield p, 3.0 - p


def evaluate(controller, scenes, r, reach_tol=0.15):
    """Collision-free episodes, drones that reached their goal, and drones stuck (not there at the end)."""
    clean = reached = total_drones = episodes = 0
    for p0, goals in scenes:
        smallest, final = run_episode(controller, p0, goals, r)
        clean += smallest >= 2 * r - 1e-3         # 1 mm tolerance for the discrete steps
        reached += (final < reach_tol).sum()
        total_drones += len(final)
        episodes += 1
    return dict(collision_free=clean / episodes, reached=reached / total_drones)


def baselines(r, v_max=1.0, filter_alpha=2.5):
    """The two reference controllers."""
    def plain(p, goals):
        return go_to_goal(p, goals, v_max)

    def lab_filter(p, goals):
        return cbf_filter.filter_velocities(go_to_goal(p, goals, v_max), p, r, v_max,
                                            alpha=filter_alpha).velocities
    return {"go-to-goal (no avoidance)": plain, "lab CBF filter": lab_filter}
