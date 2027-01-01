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

def play(striker, guard):
    if abs(striker - guard) <= COLLISION_DISTANCE: #collision
        return "Guard"
    if striker <= TARGET_EDGE: #Striker reaches target
        return "Striker"
    for step in range(int(TIME_LIMIT / TIME_STEP)):
        #T0 (p_next = p + v*t):
        new_striker = striker + striker_policy(striker, guard) * TIME_STEP 
        new_guard = guard + guard_policy(striker, guard) * TIME_STEP
        if closest_distance(striker - guard, new_striker - new_guard) <= COLLISION_DISTANCE: #collision
            return "Guard"
        striker, guard = new_striker, new_guard
        if striker < 0 or striker > LINE_LENGTH: #Striker leaves boundary
            return "Guard"
        if guard < 0 or guard > LINE_LENGTH: #Guard leaves boundary
            return "Striker"
        if striker <= TARGET_EDGE: #Striker reaches target
            return "Striker"
    return "Guard"  #time ran out

if __name__ == "__main__":
    test_starts = [(8.0, 4.0), (4.0, 8.0), (4.0, 0.0), (6.0, 0.0)]
    for striker_start, guard_start in test_starts:
        winner = play(striker_start, guard_start)
        print("Striker at", striker_start, "Guard at", guard_start, "->", winner, "wins")