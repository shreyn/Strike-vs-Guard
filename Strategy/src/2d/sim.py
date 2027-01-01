import numpy as np

STRIKER_SPEED = 1.0
GUARD_SPEED = 0.5
COLLISION_DISTANCE = 0.5
ARENA_SIZE = 10.0
TARGET_CENTER = np.array([5.0, 1.0])
TARGET_RADIUS = 1.0
TIME_STEP = 0.05
TIME_LIMIT = 30.0

def velocity_towards(start, goal, speed):
    direction = goal - start
    distance = np.linalg.norm(direction)
    if distance == 0:
        return np.zeros(2)
    return speed * direction / distance

def closest_distance(gap_before, gap_after):
    gap_change = gap_after - gap_before
    change_squared = np.dot(gap_change, gap_change)
    fraction = 0.0
    if change_squared > 0:
        fraction = np.clip(-np.dot(gap_before, gap_change) / change_squared, 0.0, 1.0)  # when in the step they are closest
    return np.linalg.norm(gap_before + fraction * gap_change)

def in_target(position):
    return np.linalg.norm(position - TARGET_CENTER) <= TARGET_RADIUS

def in_arena(position):
    return np.all(position >= 0) and np.all(position <= ARENA_SIZE)

def striker_policy(striker, guard):
    return velocity_towards(striker, TARGET_CENTER, STRIKER_SPEED)  # fly straight at the target

def guard_policy(striker, guard):
    path = TARGET_CENTER - striker
    fraction = np.clip(np.dot(guard - striker, path) / np.dot(path, path), 0.0, 1.0)
    block_point = striker + fraction * path  # nearest point of the Striker's straight path
    if np.linalg.norm(block_point - guard) < 0.1:
        block_point = striker  # already on the path, so go at the Striker
    return velocity_towards(guard, block_point, GUARD_SPEED)

def play(striker, guard, striker_moves=striker_policy, guard_moves=guard_policy, time_step=TIME_STEP, history=None):
    if np.linalg.norm(striker - guard) <= COLLISION_DISTANCE:
        return "Guard"
    if in_target(striker):
        return "Striker"
    for step in range(int(TIME_LIMIT / time_step)):
        new_striker = striker + striker_moves(striker, guard) * time_step
        new_guard = guard + guard_moves(striker, guard) * time_step
        if history is not None:
            history.append((new_striker, new_guard))
        if closest_distance(striker - guard, new_striker - new_guard) <= COLLISION_DISTANCE:
            return "Guard"
        striker, guard = new_striker, new_guard
        if not in_arena(striker):
            return "Guard"
        if not in_arena(guard):
            return "Striker"
        if in_target(striker):
            return "Striker"
    return "Guard"  # time ran out

if __name__ == "__main__":
    test_starts = [((5, 9), (5, 4)), ((5, 9), (9, 9)), ((1, 6), (6, 4)), ((9, 5), (6, 3))]
    for striker_start, guard_start in test_starts:
        winner = play(np.array(striker_start, float), np.array(guard_start, float))
        print("Striker at", striker_start, "Guard at", guard_start, "->", winner, "wins")