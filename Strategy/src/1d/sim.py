STRIKER_SPEED = 1.0
GUARD_SPEED = 0.5
COLLISION_DISTANCE = 0.5
LINE_LENGTH = 10.0
TARGET_EDGE = 2.0
TIME_STEP = 0.05
TIME_LIMIT = 30.0

def closest_distance(gap_before, gap_after):
    if gap_before * gap_after <= 0: return 0.0  #they crossed during the step
    return min(abs(gap_before), abs(gap_after))

def striker_policy(striker, guard):
    return -STRIKER_SPEED  # fly left, at the target

def guard_policy(striker, guard):
    if striker > guard: return GUARD_SPEED  #Striker is to the right
    return -GUARD_SPEED

"""
1. Asks each policy for a velocity command
2. moves both drones
3. Checks for a collision / someone leaving boundary / Striker reaching target
4. Repeats until someone wins / time runs out
"""
def play(striker, guard, striker_moves=striker_policy, guard_moves=guard_policy, time_step=TIME_STEP):
    if round(abs(striker - guard), 6) <= COLLISION_DISTANCE:
        return "Guard"
    if striker <= TARGET_EDGE:
        return "Striker"
    for step in range(int(TIME_LIMIT / time_step)):
        new_striker = round(striker + striker_moves(striker, guard) * time_step, 6)  #rounding removes tiny decimal errors
        new_guard = round(guard + guard_moves(striker, guard) * time_step, 6)
        if closest_distance(round(striker - guard, 6), round(new_striker - new_guard, 6)) <= COLLISION_DISTANCE:
            return "Guard"
        striker, guard = new_striker, new_guard
        if striker < 0 or striker > LINE_LENGTH:
            return "Guard"
        if guard < 0 or guard > LINE_LENGTH:
            return "Striker"
        if striker <= TARGET_EDGE:
            return "Striker"
    return "Guard"  # time ran out

if __name__ == "__main__":
    test_starts = [(8.0, 4.0), (4.0, 8.0), (4.0, 0.0), (6.0, 0.0)]
    for striker_start, guard_start in test_starts:
        winner = play(striker_start, guard_start)
        print("Striker at", striker_start, "Guard at", guard_start, "->", winner, "wins")