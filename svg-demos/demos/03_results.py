"""Demo 3: the trained model. Same scenes, four controllers; the learned barrier h; the policy flying.

Writes to outputs/:
  03_trajectories.png    two scenes flown by 4 controllers, plus the smallest gap over time
  03_barrier_h.png       the learned h for ONE neighbour, next to the true collision circle
  03_learned_policy.gif  the learned policy on the "meet in the middle" scene, with each drone's h

Run:  .venv/bin/python demos/03_results.py [seed]      (trains seed 0 first if there is no checkpoint)
"""
import sys

from viz_common import *  # noqa: F401,F403  (paths, CFG, load_or_train, fly, ...)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle

from evaluate import antipodal_scenes, random_scenes, baselines


def draw_scene(ax, traj, goals, title):
    """One trajectory plot: path, start (dotted circle), end (filled circle), goal (star)."""
    for i in range(traj.shape[1]):
        c = COLORS[i]
        ax.plot(traj[:, i, 0], traj[:, i, 1], color=c, lw=1.6, alpha=0.8)
        ax.add_patch(Circle(traj[0, i], R_DRONE, fill=False, ec=c, ls=":", lw=1))
        ax.add_patch(Circle(traj[-1, i], R_DRONE, fc=c, alpha=0.35, ec=c))
        ax.plot(*goals[i], marker="*", ms=14, color=c, mec="k", mew=0.6, zorder=5)
    gap = gap_over_time(traj).min()
    ok = gap >= 2 * R_DRONE - 1e-3
    ax.set_title(f"{title}\nsmallest gap {gap:.2f} (need {2 * R_DRONE:.1f})  " + ("safe" if ok else "COLLISION"),
                 fontsize=9, color="k" if ok else "crimson")
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])


def figure_trajectories(controllers, scenes, path):
    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 0.8])
    gap_axes = [fig.add_subplot(gs[2, :2]), fig.add_subplot(gs[2, 2:])]
    line_colors = ["#999999", "#1f77b4", "#d95f02", "#2ca02c"]
    for row, (label, (p0, goals)) in enumerate(scenes):
        for col, (name, ctrl) in enumerate(controllers.items()):
            ax = fig.add_subplot(gs[row, col])
            traj = fly(ctrl, p0, goals)
            draw_scene(ax, traj, goals, name)
            if col == 0:
                ax.set_ylabel(label, fontsize=11)
            gap_axes[row].plot(np.arange(len(traj)) * DT, gap_over_time(traj), color=line_colors[col], lw=2, label=name)
        gap_axes[row].axhline(2 * R_DRONE, color="crimson", ls="--", lw=1)
        gap_axes[row].text(0.1, 2 * R_DRONE + 0.02, "collision below this line", color="crimson", fontsize=8)
        gap_axes[row].set_title(f"{label}: smallest distance between any two drones", fontsize=10)
        gap_axes[row].set_xlabel("time (s)"); gap_axes[row].set_ylim(0, 2.2)
        gap_axes[row].legend(fontsize=7, loc="upper right")
    fig.suptitle("Same start and goals (stars), four controllers.  Dotted circle = start, filled = end.", fontsize=12)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def figure_barrier(h_net, path):
    """h of drone 0 (at the origin) when ONE neighbour sits at offset (x, y). True collision circle has radius 2r."""
    xs = np.linspace(-1.5, 1.5, 61)
    goals = np.zeros((2, 2))

    def h_at(x, y):
        return h_net(build_graph(np.array([[0.0, 0.0], [x, y]]), goals, CFG["R"]))[0, 0].item()

    with torch.no_grad():
        H = np.array([[h_at(x, y) for x in xs] for y in xs])
        d = np.linspace(0.05, 1.5, 100)
        hs = [h_at(x, 0.0) for x in d]
    X, Y = np.meshgrid(xs, xs)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    im = axes[0].pcolormesh(X, Y, H, cmap="RdBu", shading="auto", vmin=-np.abs(H).max(), vmax=np.abs(H).max())
    axes[0].contour(X, Y, H, levels=[0], colors="k", linewidths=2)
    axes[0].add_patch(Circle((0, 0), 2 * R_DRONE, fill=False, ec="limegreen", lw=2, ls="--"))
    axes[0].plot(0, 0, "ko"); axes[0].set_aspect("equal")
    axes[0].set_title("learned h of drone 0 (neighbour at that spot)\nblack = where h=0,  green dashed = true collision circle (2r)", fontsize=9)
    axes[0].set_xlabel("neighbour x offset"); axes[0].set_ylabel("neighbour y offset")
    fig.colorbar(im, ax=axes[0], label="h  (blue = safe, red = unsafe)")
    axes[1].plot(d, hs, lw=2, label="learned h")
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].axvline(2 * R_DRONE, color="limegreen", ls="--", label="true collision distance 2r")
    axes[1].set_xlabel("distance to the neighbour"); axes[1].set_ylabel("h")
    axes[1].set_title("slice through the left picture: h should cross 0 at the green line", fontsize=9)
    axes[1].legend()
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def animate(ctrl, h_net, p0, goals, path, T_sec=6.0, every=3):
    """The policy flying, with each drone's h plotted next to it."""
    traj = fly(ctrl, p0, goals, T_sec)
    with torch.no_grad():
        hs = np.array([h_net(build_graph(p, goals, CFG["R"])).squeeze(1).numpy() for p in traj[::every]])
    frames = list(range(0, len(traj), every))
    t = np.arange(len(traj)) * DT
    fig, (ax, axh) = plt.subplots(1, 2, figsize=(11, 5), gridspec_kw=dict(width_ratios=[1.2, 1]))
    ax.set_xlim(-0.2, 3.2); ax.set_ylim(-0.2, 3.2); ax.set_aspect("equal")
    for i in range(len(goals)):
        ax.plot(*goals[i], marker="*", ms=14, color=COLORS[i], mec="k", zorder=1)
    circles = [Circle(traj[0, i], R_DRONE, fc=COLORS[i], alpha=0.6, ec="k") for i in range(len(goals))]
    for c in circles:
        ax.add_patch(c)
    trails = [ax.plot([], [], color=COLORS[i], lw=1.2, alpha=0.6)[0] for i in range(len(goals))]
    title = ax.set_title("")
    for i in range(len(goals)):
        axh.plot(t[::every], hs[:, i], color=COLORS[i], lw=1.8, label=f"drone {i}")
    axh.axhline(0, color="k", lw=0.8); axh.set_xlabel("time (s)"); axh.set_ylabel("h  (below 0 = barrier says unsafe)")
    axh.set_title("each drone's learned h"); axh.legend(fontsize=8)
    cursor = axh.axvline(0, color="gray")

    def update(k):
        f = frames[k]
        for i, c in enumerate(circles):
            c.center = traj[f, i]
            trails[i].set_data(traj[:f + 1, i, 0], traj[:f + 1, i, 1])
        title.set_text(f"t={t[f]:.1f}s   smallest gap {min_distance(traj[f]).min():.2f} (collision < {2 * R_DRONE:.1f})")
        cursor.set_xdata([t[f], t[f]])
        return circles + trails

    FuncAnimation(fig, update, frames=len(frames)).save(path, writer=PillowWriter(fps=20), dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    h_net, policy = load_or_train(seed)
    learned = learned_controller(policy)
    base = baselines(R_DRONE)
    controllers = {"go-to-goal (no avoidance)": base["go-to-goal (no avoidance)"],
                   "lab CBF filter": base["lab CBF filter"],
                   "teacher (learned h + formula)": teacher_controller(h_net),
                   "learned policy": learned}

    anti = next(antipodal_scenes(1, 4, 1.5, np.random.default_rng(5)))
    # a random scene where plain go-to-goal crashes but the learned policy does not
    rand = None
    for p0, goals in random_scenes(200, 4, 3.0, np.random.default_rng(11), R_DRONE):
        crashes = gap_over_time(fly(controllers["go-to-goal (no avoidance)"], p0, goals, 6)).min() < 2 * R_DRONE
        safe = gap_over_time(fly(learned, p0, goals, 6)).min() >= 2 * R_DRONE
        if crashes and safe:
            rand = (p0, goals)
            break
    rand = rand or next(random_scenes(1, 4, 3.0, np.random.default_rng(11), R_DRONE))

    figure_trajectories(controllers, [("meet in the middle", anti), ("random scene", rand)], OUT / "03_trajectories.png")
    figure_barrier(h_net, OUT / "03_barrier_h.png")
    animate(learned, h_net, *anti, OUT / "03_learned_policy.gif")
    print("wrote 03_trajectories.png, 03_barrier_h.png, 03_learned_policy.gif in", OUT)
