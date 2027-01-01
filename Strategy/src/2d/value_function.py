import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sim import STRIKER_SPEED, GUARD_SPEED, COLLISION_DISTANCE, ARENA_SIZE, TARGET_CENTER, TARGET_RADIUS

GRID_SPACING = 0.25
TIME_STEP = 0.5
NUM_POINTS = int(ARENA_SIZE / GRID_SPACING) + 1
NUM_CELLS = NUM_POINTS * NUM_POINTS  # number of places one drone can be
TOUCHING = 1e-6  # so that a distance of exactly d_c counts as a collision

grid_x, grid_y = np.divmod(np.arange(NUM_CELLS), NUM_POINTS)  # cell number -> grid indices
positions = np.stack([grid_x, grid_y], axis=1) * GRID_SPACING

def allowed_moves(speed):
    reach = round(speed * TIME_STEP / GRID_SPACING)  # grid cells per step
    offsets = range(-reach, reach + 1)
    return [(dx, dy) for dx in offsets for dy in offsets if dx * dx + dy * dy <= reach * reach]

STRIKER_MOVES = allowed_moves(STRIKER_SPEED)
GUARD_MOVES = allowed_moves(GUARD_SPEED)

def next_cells(move):
    new_x, new_y = grid_x + move[0], grid_y + move[1]
    inside = (new_x >= 0) & (new_x < NUM_POINTS) & (new_y >= 0) & (new_y < NUM_POINTS)
    return np.where(inside, new_x * NUM_POINTS + new_y, 0), inside

NUM_GAPS = 2 * NUM_POINTS - 1  # possible gaps between the drones along one axis
gap_number = ((grid_x[:, None] - grid_x[None, :] + NUM_POINTS - 1) * NUM_GAPS + (grid_y[:, None] - grid_y[None, :] + NUM_POINTS - 1)).astype(np.int32)
gap_x, gap_y = np.divmod(np.arange(NUM_GAPS * NUM_GAPS), NUM_GAPS)
gaps = np.stack([gap_x, gap_y], axis=1) * GRID_SPACING - (NUM_POINTS - 1) * GRID_SPACING

def collision_during_move(striker_move, guard_move):
    change = (np.array(striker_move) - np.array(guard_move)) * GRID_SPACING
    fraction = 0.0
    if change @ change > 0:
        fraction = np.clip(-(gaps @ change) / (change @ change), 0.0, 1.0)[:, None]  # closest moment
    closest = np.linalg.norm(gaps + fraction * change, axis=1)
    return (COLLISION_DISTANCE + TOUCHING - closest).astype(np.float32)  # > 0 if they hit

move_scores = [[collision_during_move(s, g) for g in GUARD_MOVES] for s in STRIKER_MOVES]

target_score = (np.linalg.norm(positions - TARGET_CENTER, axis=1) - TARGET_RADIUS).astype(np.float32)[:, None]  # l(x)
collision_score = collision_during_move((0, 0), (0, 0))[gap_number]  # g(x)

def outcomes(value, striker_number, guard_number):
    striker_next, striker_inside = next_cells(STRIKER_MOVES[striker_number])
    guard_next, guard_inside = next_cells(GUARD_MOVES[guard_number])
    result = value.take(striker_next, axis=0).take(guard_next, axis=1)
    np.maximum(result, move_scores[striker_number][guard_number].take(gap_number), out=result)
    result[:, ~guard_inside] = -100.0  # a Guard that leaves the arena loses
    result[~striker_inside, :] = 100.0  # a Striker that leaves the arena loses
    return result

def improve(value):
    striker_best = np.full(value.shape, 100.0, dtype=np.float32)
    for striker_number in range(len(STRIKER_MOVES)):
        guard_best = np.full(value.shape, -100.0, dtype=np.float32)
        for guard_number in range(len(GUARD_MOVES)):
            np.maximum(guard_best, outcomes(value, striker_number, guard_number), out=guard_best)  # Guard's worst reply
        np.minimum(striker_best, guard_best, out=striker_best)  # Striker's best move
    return np.maximum(collision_score, np.minimum(target_score, striker_best))

def solve():
    value = np.maximum(target_score, collision_score)  # V_0
    win_sweep = np.where(value <= 0, 0, 1000).astype(np.int16)  # sweep at which the Striker first wins
    for sweep in range(1, 200):
        new_value = improve(value)
        win_sweep[(new_value <= 0) & (win_sweep == 1000)] = sweep
        changed = np.count_nonzero(np.abs(new_value - value) > 1e-5)
        print("Sweep", sweep, "changed", changed, "entries", flush=True)
        value = new_value
        if changed == 0:
            break
    return value, win_sweep

def cell_of(position):
    x, y = np.round(np.array(position) / GRID_SPACING).astype(int)
    return x * NUM_POINTS + y

def plot(value, guard_position):
    striker_values = value[:, cell_of(guard_position)].reshape(NUM_POINTS, NUM_POINTS)
    edge = GRID_SPACING / 2
    plt.imshow((striker_values > 0).T, origin="lower", extent=[-edge, ARENA_SIZE + edge, -edge, ARENA_SIZE + edge], cmap=ListedColormap(["coral", "teal"]), vmin=0, vmax=1)
    plt.gca().add_patch(plt.Circle(TARGET_CENTER, TARGET_RADIUS, fill=False, color="black"))
    plt.plot(*guard_position, "wo", markeredgecolor="black", markersize=10)
    plt.title("Striker start: orange = Striker wins, teal = Guard wins")
    plt.savefig("value.png")
    plt.show()

if __name__ == "__main__":
    value, win_sweep = solve()
    np.savez("value.npz", value=value, win_sweep=win_sweep)
    plot(value, (5.0, 4.0))