import numpy as np
import sim
from value_function import solve, next_indices, GRID_SPACING, TIME_STEP, STRIKER_STEP, GUARD_STEP

value = solve()

"""
Builds V table above

Then both drones read it to choose moves (either left, stay, or right)
- STriker wants a small V. For each of its moves, it checks Guard's worst reply, then takes the best of those
    Ex: Striker \ Guard	left	stay	right	worst case (largest)
                left	-2.0	-1.0	0.5	    0.5
                stay	-0.3	-0.2	-0.1	-0.1
                right	0.4	    -1.5	0.2	    0.4
    - Look at each row, take the largets number: Guard's best reply
    - Look down last col, take the smallest
    => Striker choose Stay
=> min_uS max_uG V(next)
    
Checks that winner matches the table

NOTICE: V already accounts for the whole rest of the game (can't be lured into a losing position)
"""


def best_striker_index(i, j):
    worst_cases = []
    for next_i in next_indices(i, STRIKER_STEP):
        worst_cases.append(max(value[next_i, next_j] for next_j in next_indices(j, GUARD_STEP)))
    return next_indices(i, STRIKER_STEP)[int(np.argmin(worst_cases))]  # ties go to the left move

def striker_policy(striker, guard):
    i, j = round(striker / GRID_SPACING), round(guard / GRID_SPACING)
    return (best_striker_index(i, j) - i) * GRID_SPACING / TIME_STEP  # grid move -> velocity

def guard_policy(striker, guard):
    i, j = round(striker / GRID_SPACING), round(guard / GRID_SPACING)
    next_i = best_striker_index(i, j)  # the Guard replies to the Striker's move
    next_j = max(next_indices(j, GUARD_STEP), key=lambda candidate: value[next_i, candidate])
    return (next_j - j) * GRID_SPACING / TIME_STEP

if __name__ == "__main__":
    mismatches = 0
    total = 0
    for i in range(len(value)):
        for j in range(len(value)):
            winner = sim.play(i / 10, j / 10, striker_policy, guard_policy, TIME_STEP)
            predicted = "Striker" if value[i, j] <= 0 else "Guard"
            mismatches += winner != predicted
            total += 1
    print("Referee disagrees with V on", mismatches, "of", total, "starts")