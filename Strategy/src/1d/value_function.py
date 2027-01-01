import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sim import STRIKER_SPEED, GUARD_SPEED, COLLISION_DISTANCE, LINE_LENGTH, TARGET_EDGE

GRID_SPACING = 0.1
TIME_STEP = 0.2
NUM_POINTS = int(LINE_LENGTH / GRID_SPACING) + 1
STRIKER_STEP = round(STRIKER_SPEED * TIME_STEP / GRID_SPACING)  #grid cells per move
GUARD_STEP = round(GUARD_SPEED * TIME_STEP / GRID_SPACING)
positions = np.arange(NUM_POINTS) / 10

def target_score(striker_index): #l(x)
    return positions[striker_index] - TARGET_EDGE  # <= 0 in the target

def collision_score(striker_index, guard_index): #g(x)
    gap = abs(positions[striker_index] - positions[guard_index])
    return COLLISION_DISTANCE + GRID_SPACING / 2 - gap  # > 0 if collided (touching counts)

def next_indices(index, step):
    return [max(index - step, 0), index, min(index + step, NUM_POINTS - 1)]  # left, stay, right

def first_guess(): #V_0 = max(l, g): Striker only wins if it has already won
    value = np.zeros((NUM_POINTS, NUM_POINTS))
    for i in range(NUM_POINTS):
        for j in range(NUM_POINTS):
            value[i, j] = max(target_score(i), collision_score(i, j))
    return value

"""
V is a table with one real number per pair (pS, pG)
- V>0: Guard wins
- V<=0: Striker wins

V_new(x) = max{g(x), min{l(x), min_uS max_uG V(x_next)}}
- max_uG: for one Striker move, assume the Guard gives worst reply
- min_uS: Striker picks best move, knowing above
- min{l, ..}: if Striker is in target already, it won
- max{g, ...}: if they've collided, nothing else matters

repeat until the table stops changing
"""
def improve(value):
    new_value = np.zeros((NUM_POINTS, NUM_POINTS))
    for i in range(NUM_POINTS):
        for j in range(NUM_POINTS):
            striker_best = np.inf
            for next_i in next_indices(i, STRIKER_STEP):
                guard_best = -np.inf
                for next_j in next_indices(j, GUARD_STEP):
                    guard_best = max(guard_best, value[next_i, next_j])  # Guard's worst reply
                striker_best = min(striker_best, guard_best)  # Striker's best move
            new_value[i, j] = max(collision_score(i, j), min(target_score(i), striker_best))
    return new_value

def solve():
    value = first_guess()
    for sweep in range(1000):
        new_value = improve(value)
        if np.allclose(new_value, value):
            print("Stopped changing after", sweep, "sweeps")
            return new_value
        value = new_value
    return value

if __name__ == "__main__":
    value = solve()
    for striker_start, guard_start in [(8.0, 4.0), (4.0, 8.0), (4.0, 0.0), (6.0, 0.0)]:
        result = value[round(striker_start * 10), round(guard_start * 10)]
        winner = "Striker" if result <= 0 else "Guard"
        print("Striker at", striker_start, "Guard at", guard_start, "V =", round(float(result), 2), "->", winner, "wins")
    guard_wins = (value > 0).T  # transpose so the Striker is on the x axis
    plt.imshow(guard_wins, origin="lower", extent=[0, LINE_LENGTH, 0, LINE_LENGTH], cmap=ListedColormap(["coral", "teal"]), vmin=0, vmax=1)
    plt.xlabel("Striker start position")
    plt.ylabel("Guard start position")
    plt.title("Orange: Striker wins.  Teal: Guard wins.")
    plt.savefig("value.png")
    plt.show()