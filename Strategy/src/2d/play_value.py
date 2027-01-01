from pathlib import Path
import numpy as np
import sim
from value_function import GRID_SPACING, TIME_STEP, NUM_POINTS, STRIKER_MOVES, GUARD_MOVES, move_scores, gap_number, cell_of

table = np.load(Path(__file__).parent / "value.npz")  # made by value_function.py
value = table["value"]
win_sweep = table["win_sweep"]

def snap(position):
    return np.round(np.array(position) / GRID_SPACING) * GRID_SPACING  # nearest grid point

def cell_after(cell, move):
    x, y = divmod(cell, NUM_POINTS)
    new_x, new_y = x + move[0], y + move[1]
    if 0 <= new_x < NUM_POINTS and 0 <= new_y < NUM_POINTS:
        return new_x * NUM_POINTS + new_y
    return None  # leaves the arena

def best_moves(striker_cell, guard_cell):
    best_key = None
    for striker_number, striker_move in enumerate(STRIKER_MOVES):
        striker_next = cell_after(striker_cell, striker_move)
        if striker_next is None:
            continue
        replies = []
        for guard_number, guard_move in enumerate(GUARD_MOVES):
            guard_next = cell_after(guard_cell, guard_move)
            if guard_next is None:
                continue
            collision = move_scores[striker_number][guard_number][gap_number[striker_cell, guard_cell]]
            score = max(value[striker_next, guard_next], collision)
            replies.append((score > 0, win_sweep[striker_next, guard_next], score, guard_number))
        guard_reply = max(replies)  # block if possible, otherwise delay
        guard_can_block, slowest_sweep, _, guard_number = guard_reply
        worst_score = max(reply[2] for reply in replies)
        if guard_can_block:
            key = (1, worst_score, 0)
        else:
            key = (0, slowest_sweep, worst_score)  # winning moves first, fastest one
        if best_key is None or key < best_key:
            best_key, best = key, (striker_number, guard_number)
    return best

def to_velocity(move):
    return np.array(move) * GRID_SPACING / TIME_STEP

def striker_policy(striker, guard):
    striker_number, _ = best_moves(cell_of(striker), cell_of(guard))
    return to_velocity(STRIKER_MOVES[striker_number])

def guard_policy(striker, guard):
    _, guard_number = best_moves(cell_of(striker), cell_of(guard))
    return to_velocity(GUARD_MOVES[guard_number])

def predicted_winner(striker, guard):
    return "Striker" if value[cell_of(striker), cell_of(guard)] <= 0 else "Guard"

if __name__ == "__main__":
    random = np.random.default_rng(0)
    mismatches = 0
    for game in range(2000):
        striker, guard = snap(random.uniform(0, 10, 2)), snap(random.uniform(0, 10, 2))
        winner = sim.play(striker, guard, striker_policy, guard_policy, TIME_STEP)
        start_is_trivial = sim.in_target(striker) or np.linalg.norm(striker - guard) <= sim.COLLISION_DISTANCE
        if not start_is_trivial:
            mismatches += winner != predicted_winner(striker, guard)
    print("Referee disagrees with V on", mismatches, "games")