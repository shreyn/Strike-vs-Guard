import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
import sim
from value_function import positions, GRID_SPACING, TIME_STEP, LINE_LENGTH
from play_value import value, striker_policy, guard_policy

"""
3D plot of the V table, with games played from V drawn on the surface
- height and color: V (orange, below 0: Striker wins. teal, above 0: Guard wins)
- black line: one game, from the dot (start) along the arrows to where it ends
- solid: Striker wins, dashed: Guard wins
"""

STARTS = [(8.0, 4.0), (6.0, 0.0), (4.0, 0.0), (4.0, 8.0), (7.0, 9.0)]  # (striker, guard)

def play_path(striker_start, guard_start): #plays one game, returns the winner and every position on the way
    path = [(striker_start, guard_start)]
    def recording_striker(striker, guard):
        velocity = striker_policy(striker, guard)
        next_striker = striker + velocity * TIME_STEP
        next_guard = guard + guard_policy(striker, guard) * TIME_STEP
        path.append((round(next_striker, 6), round(next_guard, 6)))
        return velocity
    winner = sim.play(striker_start, guard_start, recording_striker, guard_policy, TIME_STEP)
    return winner, np.array(path)

def height(path): #V under each point of the path
    indices = np.round(path / GRID_SPACING).astype(int)
    return value[indices[:, 0], indices[:, 1]]

if __name__ == "__main__":
    colors = LinearSegmentedColormap.from_list("winner", ["coral", "#f0efec", "teal"])
    norm = TwoSlopeNorm(vmin=value.min(), vcenter=0, vmax=value.max())
    figure = plt.figure(figsize=(11, 8.5))
    axis = figure.add_subplot(projection="3d", computed_zorder=False)  # keeps the paths on top of the surface
    striker_grid, guard_grid = np.meshgrid(positions, positions, indexing="ij")  # same order as value[i, j]
    surface = axis.plot_surface(striker_grid, guard_grid, value, cmap=colors, norm=norm, rstride=1, cstride=1, linewidth=0, zorder=1)

    for striker_start, guard_start in STARTS:
        winner, path = play_path(striker_start, guard_start)
        z = height(path) + 0.04  # lifted a little so the line is not inside the surface
        style = "-" if winner == "Striker" else "--"
        axis.plot(path[:, 0], path[:, 1], z, style, color="black", linewidth=2, zorder=2)
        axis.scatter(*path[0], z[0], color="black", s=35, depthshade=False, zorder=3)
        points = np.column_stack([path, z])
        for end in {len(points) // 2, len(points) - 1}:  # arrowheads: halfway and at the end
            direction = points[end] - points[end - 1]
            axis.quiver(*points[end], *(direction / np.linalg.norm(direction)), length=0.5, arrow_length_ratio=1.0, color="black", zorder=3)

    axis.set_xlabel("Striker position")
    axis.set_ylabel("Guard position")
    axis.set_zlabel("V")
    axis.set_xlim(0, LINE_LENGTH)
    axis.set_ylim(0, LINE_LENGTH)
    axis.view_init(elev=28, azim=-60)
    axis.set_title("V and games played from it")
    figure.colorbar(surface, ax=axis, shrink=0.6, pad=0.08, label="V  (<= 0: Striker wins,  > 0: Guard wins)")
    keys = [Line2D([], [], color="black", marker="o", linestyle="", label="start"),
            Line2D([], [], color="black", linestyle="-", label="game the Striker wins"),
            Line2D([], [], color="black", linestyle="--", label="game the Guard wins")]
    figure.legend(handles=keys, loc="lower center", ncols=3, frameon=False)
    plt.savefig("value_moves.png", dpi=150)
    plt.show()  # drag to rotate
