"""Demo 1: head-on swap, with and without the CBF safety filter.

Two drones fly toward each other's start point. Three runs, same nominal
controller (straight to goal at top speed):
  A) filter OFF            -> they fly through each other (collision)
  B) filter ON, small offset -> they slide around each other, no collision
  C) filter ON, perfectly symmetric -> deadlock (see Sec 5.4 of the writeup)

Safe means  gap = ||p_i - p_j|| >= 2r  (h = gap^2 - (2r)^2 >= 0).
Run from the svg-demos folder:  .venv/bin/python demos/01_head_on.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.gridspec import GridSpec
import numpy as np

from sim import pair_gap, simulate

R, V_MAX, ALPHA, DT = 0.3, 1.0, 2.5, 0.02
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)


def scenario(offset: float):
    p0 = [[0.0, offset], [4.0, -offset]]
    goals = [[4.0, 0.0], [0.0, 0.0]]
    return p0, goals


RUNS = [
    ("A) filter OFF", scenario(0.05), False),
    ("B) filter ON", scenario(0.05), True),
    ("C) filter ON, symmetric (deadlock)", scenario(0.0), True),
]
COLORS = ["tab:blue", "tab:red"]

results = []
for name, (p0, goals), use_cbf in RUNS:
    traj, n_corr = simulate(p0, goals, use_cbf=use_cbf, r=R, v_max=V_MAX,
                            alpha=ALPHA, dt=DT)
    results.append((name, goals, traj, n_corr))
    gap = pair_gap(traj)
    print(f"{name:40s} min gap = {gap.min():.3f} m (safe >= {2*R:.2f})  "
          f"filter active {n_corr}/{len(traj)-1} steps  "
          f"final dist to goal = "
          f"{np.linalg.norm(traj[-1] - np.array(goals), axis=1).round(2).tolist()}")

# ---- checks: the safety claim is tested, not just plotted ------------------
gap_off = pair_gap(results[0][2]).min()
gap_on = pair_gap(results[1][2]).min()
gap_sym = pair_gap(results[2][2]).min()
TOL = 1e-3
assert gap_off < 2 * R, "unfiltered run should collide"
assert gap_on >= 2 * R - TOL, f"filter let drones get too close: {gap_on:.4f}"
assert gap_sym >= 2 * R - TOL, f"symmetric run violated safety: {gap_sym:.4f}"
goal_err_B = np.linalg.norm(results[1][2][-1] - np.array(results[1][1]), axis=1)
assert goal_err_B.max() < 0.1, "run B should reach its goals"
goal_err_C = np.linalg.norm(results[2][2][-1] - np.array(results[2][1]), axis=1)
print("checks passed. Run C reached goals?", bool(goal_err_C.max() < 0.1))

# ---- static figure ---------------------------------------------------------
t = np.arange(len(results[0][2])) * DT
fig = plt.figure(figsize=(13, 7))
gs = GridSpec(2, 3, height_ratios=[1.3, 1], figure=fig)
for k, (name, goals, traj, _) in enumerate(results):
    ax = fig.add_subplot(gs[0, k])
    for d in range(2):
        ax.plot(traj[:, d, 0], traj[:, d, 1], color=COLORS[d], lw=1.5)
        ax.add_patch(plt.Circle(traj[-1, d], R, color=COLORS[d], alpha=0.25))
        ax.plot(*goals[d], marker="*", ms=12, color=COLORS[d], ls="")
        ax.plot(*traj[0, d], marker="o", ms=5, color=COLORS[d])
    ax.set_title(name, fontsize=10)
    ax.set_aspect("equal"); ax.set_xlim(-0.6, 4.6); ax.set_ylim(-1.2, 1.2)
    ax.grid(alpha=0.3)
ax = fig.add_subplot(gs[1, :])
for (name, _, traj, _), ls in zip(results, ["-", "-", "--"]):
    ax.plot(t, pair_gap(traj), ls, label=name)
ax.axhline(2 * R, color="k", lw=1)
ax.text(t[-1], 2 * R + 0.05, "collision distance 2r", ha="right", fontsize=9)
ax.set_xlabel("time (s)"); ax.set_ylabel("distance between drones (m)")
ax.legend(); ax.grid(alpha=0.3)
fig.suptitle("Demo 1: head-on swap with a CBF safety filter")
fig.tight_layout()
fig.savefig(OUT / "01_head_on.png", dpi=130)

# ---- GIF -------------------------------------------------------------------
fig2, axes = plt.subplots(1, 3, figsize=(13, 3.6))
step = 5
frames = range(0, len(t), step)
artists = []
for ax, (name, goals, traj, _) in zip(axes, results):
    ax.set_title(name, fontsize=9); ax.set_aspect("equal")
    ax.set_xlim(-0.6, 4.6); ax.set_ylim(-1.2, 1.2); ax.grid(alpha=0.3)
    arts = []
    for d in range(2):
        ax.plot(*goals[d], marker="*", ms=11, color=COLORS[d], ls="")
        trail, = ax.plot([], [], color=COLORS[d], lw=1.2)
        body = plt.Circle(traj[0, d], R, color=COLORS[d], alpha=0.5)
        ax.add_patch(body)
        arts.append((trail, body))
    artists.append(arts)

def update(f):
    for arts, (_, _, traj, _) in zip(artists, results):
        for d, (trail, body) in enumerate(arts):
            trail.set_data(traj[:f + 1, d, 0], traj[:f + 1, d, 1])
            body.center = traj[f, d]

FuncAnimation(fig2, update, frames=frames, interval=40).save(
    OUT / "01_head_on.gif", writer=PillowWriter(fps=25))
print("saved", OUT / "01_head_on.png", "and", OUT / "01_head_on.gif")
