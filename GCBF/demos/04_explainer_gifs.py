"""Demo 4: four short explainer GIFs, each with a caption saying what to look at.

  04_no_avoidance.gif     no safety layer: drones crash (they turn red)
  04_four_controllers.gif same scene, four controllers side by side
  04_arrows.gif           the policy's correction: light-grey arrow = straight to the goal, black = what it does (shorter = slowing down)
  04_stall.gif            a drone that stops short of its goal even though everything is safe

Run:  .venv/bin/python demos/04_explainer_gifs.py [seed]
"""
import sys

from viz_common import *  # noqa: F401,F403  (paths, CFG, load_or_train, fly, ...)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, FancyArrowPatch

from evaluate import antipodal_scenes, random_scenes, baselines

r = CFG["r"]


def in_collision(p):
    """True for each drone that overlaps another one."""
    d = np.linalg.norm(p[:, None] - p[None], axis=2) + np.eye(len(p)) * 9
    return (d < 2 * r).any(axis=1)


def make_gif(panels, p0, goals, path, headline, caption, T_sec=8.0, every=3, arrows=False, fps=20):
    """One animated panel per controller, all with the same start and goals. Drones turn red when they overlap."""
    runs = {name: fly(c, p0, goals, T_sec) for name, c in panels.items()}
    n = len(runs)
    fig, axes = plt.subplots(1, n, figsize=(max(4.6 * n, 8.5), 5.6))
    axes = np.atleast_1d(axes)
    fig.suptitle(headline, fontsize=13, fontweight="bold")
    fig.text(0.5, 0.015, caption, ha="center", va="bottom", fontsize=10)
    fig.subplots_adjust(top=0.86, bottom=0.2, left=0.03, right=0.97)
    frames = list(range(0, len(next(iter(runs.values()))), every))
    panel = []
    for ax, (name, traj), ctrl in zip(axes, runs.items(), panels.values()):
        ax.set_xlim(-0.3, 3.3); ax.set_ylim(-0.3, 3.3); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for i in range(len(goals)):
            ax.plot(*goals[i], marker="*", ms=15, color=COLORS[i], mec="k", zorder=1)
        circles = [Circle(traj[0, i], r, fc=COLORS[i], alpha=0.65, ec="k") for i in range(len(goals))]
        for c in circles:
            ax.add_patch(c)
        trails = [ax.plot([], [], color=COLORS[i], lw=1.2, alpha=0.5)[0] for i in range(len(goals))]
        panel.append(dict(ax=ax, name=name, traj=traj, ctrl=ctrl, circles=circles, trails=trails,
                          title=ax.set_title(name, fontsize=10), arrows=[]))

    def update(k):
        f = frames[k]
        for pn in panel:
            p = pn["traj"][f]
            hit = in_collision(p)
            for i, c in enumerate(pn["circles"]):
                c.center = p[i]
                c.set_edgecolor("red" if hit[i] else "k"); c.set_linewidth(3.5 if hit[i] else 1)
                pn["trails"][i].set_data(pn["traj"][:f + 1, i, 0], pn["traj"][:f + 1, i, 1])
            gap = min_distance(p).min()
            crashed = gap < 2 * r - 1e-3
            pn["title"].set_text(f"{pn['name']}\nt={f * DT:.1f}s   closest pair: {gap:.2f}" + ("  COLLISION" if crashed else ""))
            pn["title"].set_color("crimson" if crashed else "k")
            if arrows:
                for a in pn["arrows"]:
                    a.remove()
                pn["arrows"] = []
                nominal, actual = go_to_goal(p, goals, V_MAX), pn["ctrl"](p, goals)
                for i in range(len(goals)):
                    for vec, col, lw, z in ((nominal[i], "#c8c8c8", 6, 6), (actual[i], "k", 2.2, 7)):
                        arrow = FancyArrowPatch(p[i], p[i] + 0.5 * vec, arrowstyle="-|>", color=col, lw=lw,
                                                mutation_scale=12, shrinkA=0, shrinkB=0, zorder=z)
                        pn["ax"].add_patch(arrow)
                        pn["arrows"].append(arrow)
        return []

    FuncAnimation(fig, update, frames=len(frames)).save(path, writer=PillowWriter(fps=fps), dpi=70)
    plt.close(fig)
    print("wrote", path.name)


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    h_net, policy = load_or_train(seed)
    learned, teacher = learned_controller(policy), teacher_controller(h_net)
    base = baselines(r)
    plain, lab = base["go-to-goal (no avoidance)"], base["lab CBF filter"]
    anti = next(antipodal_scenes(1, 4, 1.5, np.random.default_rng(5)))

    make_gif({"go-to-goal only (no safety layer)": plain}, *anti, OUT / "04_no_avoidance.gif",
             "Without a safety layer, drones crash",
             "Every drone flies straight at its star (same colour). They all reach the middle at the same moment,\n"
             "so the circles overlap and turn RED. This is the problem the barrier has to solve.", T_sec=4.0, every=2)

    make_gif({"go-to-goal": plain, "lab filter (exact formula)": lab, "teacher (learned h)": teacher,
              "learned policy": learned}, *anti, OUT / "04_four_controllers.gif",
             "Same start, same goals, four controllers",
             "Left: crashes. Next two: the safe commands the policy copies from. Right: the trained neural-network policy.\n"
             "It curves around the others and still gets everyone to their star, never turning red.", T_sec=9.0, every=5)

    make_gif({"learned policy": learned}, *anti, OUT / "04_arrows.gif",
             "What the policy actually changes",
             "LIGHT-GREY arrow = 'go straight to my star'.  BLACK arrow = what the policy really does.\n"
             "Far from others they match. When others get close the black arrow gets short and turns: the drone slows and sidesteps.\n"
             "That change is the safety correction. Once the others have passed, the arrows match again.",
             T_sec=6.0, every=2, arrows=True)

    # a scene where the policy is safe but a drone stops short of its goal, while the lab filter gets everyone there
    found = None
    for p0, goals in random_scenes(300, 4, 3.0, np.random.default_rng(21), r):
        gd = np.linalg.norm(goals[:, None] - goals[None], axis=2) + np.eye(4) * 9
        if gd.min() < 2 * r + 0.2:            # two goals overlap: nobody can reach both, skip
            continue
        a, b = fly(learned, p0, goals, 10.0), fly(lab, p0, goals, 10.0)
        short = (np.linalg.norm(goals - a[-1], axis=1) > 0.15).any()
        lab_reaches = (np.linalg.norm(goals - b[-1], axis=1) <= 0.15).all()
        both_safe = gap_over_time(a).min() >= 2 * r - 1e-3 and gap_over_time(b).min() >= 2 * r - 1e-3
        if short and lab_reaches and both_safe:
            found = (p0, goals)
            break
    if found:
        make_gif({"lab filter": lab, "learned policy": learned}, *found, OUT / "04_stall.gif",
                 "A remaining weakness: safe, but sometimes stuck",
                 "Both are collision-free. The lab filter gets every drone to its star; the learned policy sometimes parks a drone\n"
                 "short of its star (the learned barrier is a bit over-cautious, so it stops pushing forward).", T_sec=10.0, every=5)
    else:
        print("no stall scene found")
