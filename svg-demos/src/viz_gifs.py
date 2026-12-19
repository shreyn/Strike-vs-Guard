"""Simple explainer GIFs, each with a caption saying what to look at.  Run from src/:  python viz_gifs.py

  04_no_avoidance.gif   what happens with NO safety layer (drones turn red when they overlap)
  05_four_controllers.gif  same scene, four controllers side by side
  06_arrows.gif         the learned policy's 'correction': grey arrow = where the goal is, black = what it does instead
  07_stall.gif          a failure: safe, but a drone stops short of its goal (lab filter vs ours)
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle
import numpy as np
import torch

from evaluate import antipodal_scenes, random_scenes, baselines
from policy_utils import policy_controller
from rollout import min_distance
from sim import go_to_goal
from teacher import teacher_commands
from graph import build_graph
from viz_runs import load_or_train, CFG, ALPHA, V_MAX, DT, COLORS, fly

r = CFG["r"]


def pairs_in_collision(p):
    d = np.linalg.norm(p[:, None] - p[None], axis=2) + np.eye(len(p)) * 9
    return (d < 2 * r).any(axis=1)


def make_gif(panels, p0, goals, path, headline, caption, T_sec=8.0, every=3, arrows=False, fps=20):
    """panels: {title: controller}. One animated panel per controller, all with the same start and goals."""
    n = len(panels)
    runs = {name: fly(c, p0, goals, T_sec) for name, c in panels.items()}
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 5.6))
    axes = np.atleast_1d(axes)
    fig.suptitle(headline, fontsize=13, fontweight="bold")
    fig.text(0.5, 0.015, caption, ha="center", va="bottom", fontsize=10, wrap=True)
    fig.subplots_adjust(top=0.86, bottom=0.2, left=0.03, right=0.97)
    frames = list(range(0, len(next(iter(runs.values()))), every))
    arts = []
    for ax, (name, traj) in zip(axes, runs.items()):
        ax.set_xlim(-0.3, 3.3); ax.set_ylim(-0.3, 3.3); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for i in range(len(goals)):
            ax.plot(*goals[i], marker="*", ms=15, color=COLORS[i], mec="k", zorder=1)
        circ = [Circle(traj[0, i], r, fc=COLORS[i], alpha=0.65, ec="k") for i in range(len(goals))]
        for c in circ: ax.add_patch(c)
        trail = [ax.plot([], [], color=COLORS[i], lw=1.2, alpha=0.5)[0] for i in range(len(goals))]
        ttl = ax.set_title(name, fontsize=10)
        arts.append((ax, traj, circ, trail, ttl, name, [None] * len(goals), [None] * len(goals)))

    ctrl_list = list(panels.values())

    def update(k):
        f = frames[k]
        for (ax, traj, circ, trail, ttl, name, ga, ua), ctrl in zip(arts, ctrl_list):
            p = traj[f]
            hit = pairs_in_collision(p)
            for i, c in enumerate(circ):
                c.center = p[i]
                c.set_edgecolor("red" if hit[i] else "k"); c.set_linewidth(3.5 if hit[i] else 1)
                trail[i].set_data(traj[:f + 1, i, 0], traj[:f + 1, i, 1])
            gap = min_distance(p).min()
            ttl.set_text(f"{name}\nt={f * DT:.1f}s   closest pair: {gap:.2f}" + ("  COLLISION" if gap < 2 * r - 1e-3 else ""))
            ttl.set_color("crimson" if gap < 2 * r - 1e-3 else "k")
            if arrows:
                nom, act = go_to_goal(p, goals, V_MAX), ctrl(p, goals)
                for i in range(len(goals)):
                    for store, vec, col, w in ((ga, nom[i], "#bbbbbb", 7), (ua, act[i], "k", 2)):
                        if store[i] is not None: store[i].remove()
                        store[i] = ax.annotate("", xy=p[i] + 0.5 * vec, xytext=p[i],
                                               arrowprops=dict(arrowstyle="-|>", color=col, lw=w), zorder=6)
        return []

    FuncAnimation(fig, update, frames=len(frames)).save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    h_net, policy = load_or_train(seed)
    learned = policy_controller(policy, CFG["R"], V_MAX)
    base = baselines(r)
    plain, lab = base["go-to-goal (no avoidance)"], base["lab CBF filter"]

    def teacher(p, goals):
        g = build_graph(p, goals, CFG["R"]); nom = torch.as_tensor(go_to_goal(p, goals, V_MAX), dtype=torch.float32)
        return teacher_commands(h_net, g, nom, nom, ALPHA, V_MAX).numpy().astype(float)

    anti = next(antipodal_scenes(1, 4, 1.5, np.random.default_rng(5)))

    # 04: no avoidance
    make_gif({"go-to-goal only (no safety layer)": plain}, *anti, "../outputs/04_no_avoidance.gif",
             "Without a safety layer, drones just crash",
             "Every drone flies straight at its star (same coloured star). They all cross the middle at the same moment,\n"
             "so the circles overlap and turn RED. This is the problem GCBF has to solve.", T_sec=4.0, every=2)

    # 05: four controllers
    make_gif({"go-to-goal": plain, "lab filter (exact formula)": lab, "teacher (our learned h)": teacher,
              "learned policy (what we trained)": learned}, *anti, "../outputs/05_four_controllers.gif",
             "Same start, same goals, four controllers",
             "Left: crashes. Next two: the 'answers' we copy from. Right: our neural-network policy, which learned to copy the teacher.\n"
             "It curves around the others and still gets everyone to their star, never turning red.", T_sec=9.0, every=4, fps=20)

    # 06: arrows
    make_gif({"learned policy": learned}, *anti, "../outputs/06_arrows.gif",
             "What the policy actually changes",
             "LIGHT-GREY arrow = 'go straight to my star' (the nominal command).  BLACK arrow = what the policy really does.\n"
             "When drones are far apart the arrows match. When someone gets close the black arrow bends away: that bend is the safety correction.",
             T_sec=6.0, every=2, arrows=True)

    # 07: a stall
    found = None
    for p0, goals in random_scenes(300, 4, 3.0, np.random.default_rng(21), r):
        tr = fly(learned, p0, goals, 10.0)
        gd = np.linalg.norm(goals[:, None] - goals[None], axis=2) + np.eye(4) * 9
        if gd.min() < 2 * r + 0.2:      # skip scenes where two goals overlap: nobody can reach both
            continue
        short = np.linalg.norm(goals - tr[-1], axis=1) > 0.15
        trl = fly(lab, p0, goals, 10.0)
        lab_ok = (np.linalg.norm(goals - trl[-1], axis=1) <= 0.15).all()
        safe = min(min_distance(p).min() for p in tr[::5]) >= 2 * r - 1e-3 and min(min_distance(p).min() for p in trl[::5]) >= 2 * r - 1e-3
        if short.any() and lab_ok and safe:
            found = (p0, goals); break
    if found:
        make_gif({"lab filter": lab, "learned policy": learned}, *found, "../outputs/07_stall.gif",
                 "The remaining weakness: safe, but sometimes stuck",
                 "Both are collision-free. The lab filter gets every drone to its star; our policy sometimes parks a drone a bit short of its star\n"
                 "(the learned barrier is slightly over-cautious, so it thinks a neighbour is 'too close' and stops pushing forward).",
                 T_sec=10.0, every=4)
    else:
        print("no stall scene found")
