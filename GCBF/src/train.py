from graph import build_graph
from data import sample_positions, make_labels
from networks import BarrierNetwork
from sim import go_to_goal
from lab_imports import cbf_filter
import torch

"""
Trains a network to approximate h (recall formula is h = ||p_j - p_i||^2 - (2r)^2)
Samples random points within a box, constructs the graph g, labels each drone.
Then uses the net to guess h, compute loss, compute gradients, update weights, repeat
"""

"""
NEW TRAINING: incorporates motion, so we stay within the safe region:
1. Take drones with goals.
2. Compute go-to-goal velocities, and pass them through cbf_filter. The output is the commands u, which are safe (cbf_filter says so)
3. move drones one step: p_next = p + u*dt.
4. Run network on now and next => get h_now and h_next
5. Finite difference: dot_h = (h_next − h_now)/dt.
6. Penalize the network when dot_h + alpha*h_now < 0, for drones labeled safe (plus: safe => h >= gamma, unsafe => h <= -gamma).
"""
def train(iters, N, box, R, r, margin, v_max, dt, alpha, net=None):
    if net is None:
        net = BarrierNetwork()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    gamma = 0.02

    for i in range(iters):
        # new random scene
        points = sample_positions(N, box)
        goals = sample_positions(N, box) 
        g = build_graph(points, goals, R)
        labels = make_labels(g, r, margin)

        #what network currently says
        labels = torch.as_tensor(labels, dtype=torch.float32)  # numpy -> tensor
        h_now = net(g).squeeze(1)   # (N,1) -> (N,)

        #compute goal velocities, pass through cbf_filter to get safe commands:
        nominal_command = go_to_goal(points, goals, v_max)
        safe_command = cbf_filter.filter_velocities(nominal_command, points, r, v_max, alpha=alpha).velocities

        #move drones one step:
        p_next = points + safe_command*dt

        # build graph, run network on next:
        g_next = build_graph(p_next, goals, R)
        h_next = net(g_next).squeeze(1)

        dot_h = (h_next - h_now) / dt

        safe = labels == 1
        unsafe = labels == -1

        loss = 0
        if safe.any():
            loss = loss + torch.relu(gamma - h_now[safe]).mean()  # want h >= gamma (safe => positive)
            # CBF rule. No margin here: when the lab filter is braking a drone, the rule is met exactly (= 0), so demanding >= gamma would be impossible and would wreck h.
            violation = torch.relu(-(dot_h + alpha*h_now)) #want dot_h + alpha*h >= 0
            loss = loss + violation[safe].mean()
        if unsafe.any():
            loss = loss + torch.relu(h_now[unsafe] + gamma).mean() # want h <= -gamma
        if not (safe.any() or unsafe.any()):
            continue  # nothing labeled in this scene

        # update weights
        opt.zero_grad() #clear old gradients
        loss.backward() #compute grads
        opt.step()  #nudge weights

        if i % 200 == 0:
            msg = f"Step {i}: loss {loss.item():.4f}   safe {int(safe.sum())}  unsafe {int(unsafe.sum())}"
            if safe.any():
                cbf_val = (dot_h + alpha * h_now)[safe].mean().item()
                msg += f"   mean(dot_h + alpha*h) on safe: {cbf_val:+.4f}"
            print(msg)

    return net


def accuracy(net, scenes, N, box, R, r, margin):
    """Fraction of labeled drones where the sign of h matches the label."""
    right = total = 0
    with torch.no_grad():  # we only look, no gradients needed
        for _ in range(scenes):
            points = sample_positions(N, box)
            goals = sample_positions(N, box)
            g = build_graph(points, goals, R)
            labels = make_labels(g, r, margin)
            h = net(g).squeeze(1).numpy()
            labeled = labels != 0
            right += ((h > 0) == (labels > 0))[labeled].sum()
            total += labeled.sum()
    return right / total


if __name__ == "__main__":
    cfg = dict(N=4, box=(0, 3, 0, 3), R=2.0, r=0.3, margin=0.2)
    net = train(iters=3000, v_max=1.0, dt=0.02, alpha=1.0, **cfg)
    print("accuracy on fresh scenes:", accuracy(net, scenes=500, **cfg))
