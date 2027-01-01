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

"""
Dominance region: ||q - p_G|| - d_c <= rho ||q-pS||
=> flies to the first point q of the path that lies inside Omega_G

"""
def guard_policy(striker, guard): 
    distance_to_center = np.linalg.norm(TARGET_CENTER - striker)
    direction = (TARGET_CENTER - striker) / distance_to_center
    distances_along_path = np.linspace(0, distance_to_center - TARGET_RADIUS, 200)
    path_points = striker + distances_along_path[:, None] * direction
    speed_ratio = GUARD_SPEED / STRIKER_SPEED
    shortfall = np.linalg.norm(path_points - guard, axis=1) - COLLISION_DISTANCE - speed_ratio * distances_along_path  # <= 0 means inside Omega_G
    reachable = np.where(shortfall <= 0)[0]
    best = reachable[0] if len(reachable) > 0 else np.argmin(shortfall)
    return velocity_towards(guard, path_points[best], GUARD_SPEED)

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