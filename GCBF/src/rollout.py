
import numpy as np

"""
Rollout: peeking into the future
- move the drones forward for T small steps using some controller
- check what drones get too close
"""
def min_distance(p): #distance from each drone to its nearest neigbhor
    diff = p[None, :, :] - p[:, None, :]  # diff[i, j] = p[j] - p[i] (N, N, 2)
    dist = np.linalg.norm(diff, axis=-1) 
    np.fill_diagonal(dist, np.inf)  #dist[i,i] = 0
    return dist.min(axis=1)  #nearest other drone, for each drone


# NOT USED in the final setup (only joint training of h used rollout labels; it didn't work well).
#Run the drones forward T steps of length dt
#returns collided (N,). True if that drone was closer than 2*r to another at ANY moment (including start)
def rollout(p, goals, controller, T, dt, r):
    p = np.array(p, dtype=float) #copy

    collided = min_distance(p) < 2*r #already overlapping at start?

    for i in range(T):
        velocities = controller(p, goals) #command
        p = p + velocities*dt
        collided |= min_distance(p) < 2*r  #OR with before

    return collided

def make_labels_rollout(p, goals, controller, T, dt, r):
    result = -1*(min_distance(p) < 2*r)  # -1 where overlapping now, 0 else
    collided = rollout(p, goals, controller, T, dt, r)  #includes the start
    result[~collided] = 1  #1: never collided => safe
    #drones that collided later keep 0
    return result.astype(float) 
