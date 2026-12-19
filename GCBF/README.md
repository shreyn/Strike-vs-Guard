# GCBF

A from-scratch, small-scale implementation of a **GCBF+-style safety layer** (graph neural network barrier + policy)
for the **Strike vs Guard** project: drone swarms that fly to their goals without colliding.
Everything runs on a laptop CPU (2D single-integrator drones, no GPU, no simulator).

![four controllers, same scene](docs/04_four_controllers.gif)

*Same start, same goals. Left to right: no avoidance (crash), the lab's CBF filter, the teacher built from the
learned barrier, and the trained neural-network policy.*

## What this is

Each drone has a goal. Flying straight to it is fine until drones meet in the middle. A **barrier function** `h`
gives each drone a number: `h >= 0` means safe, `h < 0` means unsafe. The safety rule is
`dot_h + alpha * h >= 0` (h may only fall as fast as `alpha * h` allows), which keeps drones out of the unsafe region.

1. **Learn h.** A graph network with attention reads the arrows to a drone's neighbours and outputs `h`.
2. **Build a teacher.** From h and PyTorch's gradient, find the command closest to "go to my goal" that obeys the rule.
3. **Train a policy.** A second graph network learns to output that command directly, so no gradient or maths is
   needed when flying.

| | Collision-free, random scenes | Collision-free, "meet in the middle" | Goals reached (random / middle) |
|---|---|---|---|
| go-to-goal, no avoidance | 2-8% | 0% | 100% / 100% |
| lab CBF filter (reference) | 100% | 100% | 90% / 96% |
| **learned policy** (5 seeds) | **92-100%** | **100%** | 48-61% / 77-100% |

4 drones, collision distance 0.6, 60 episodes per seed. The learned policy is as safe as the lab filter. It reaches
fewer goals on random scenes because the learned barrier is a little over-cautious (see the stall GIF below).
The learned h has no safety guarantee. Details, results and gotchas are in [NOTES.md](NOTES.md).

## Run it

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python demos/01_head_on.py            # no model needed
.venv/bin/python demos/03_results.py            # trains seed 0 on first run (a few minutes), then reuses it
.venv/bin/python demos/04_explainer_gifs.py
```

Train from scratch (both phases, prints the numbers in the table), from `src/`: `../.venv/bin/python train_policy.py <seed>`.
Outputs go to `outputs/` (not committed); `docs/` holds the figures shown here.
The lab's code is cloned unmodified into `external/` (not committed):
`git clone --depth 1 --single-branch --branch yikuan/SVG_ground_control https://github.com/castacks/AirStack.git external/AirStack`

## Project layout

```
external/AirStack/   lab repo, branch yikuan/SVG_ground_control (not committed)
src/                 the code
  graph.py             drones -> arrows between neighbours, neighbour mask
  data.py              random scenes, safe/unsafe labels (used to train h)
  sim.py               go-to-goal controller, simple simulator
  networks.py          AttentionBarrierNetwork (h) and AttentionPolicyNetwork (policy)
  train.py             phase A: train h
  teacher.py           h -> the closest safe command
  train_policy.py      phase B: the policy copies the teacher (h frozen)
  policy_utils.py      speed cap, policy as a plain controller
  evaluate.py          fly whole episodes, count collisions and goals reached
  lab_imports.py       access to the lab's NumPy cbf_filter
demos/               one script per demo (+ viz_common.py, shared helpers)
docs/                figures shown in this README (committed)
outputs/             scratch output and trained checkpoints (not committed)
NOTES.md             technical notes: findings, what was tried, gotchas
```

## Demos

### Demo 1: head-on drones with the lab's CBF filter
Two drones swap places. Without the filter they fly through each other; with it they slide around; a perfectly
symmetric swap deadlocks.

![head-on demo](docs/01_head_on.gif)
![head-on plot](docs/01_head_on.png)

### Demo 2: what a simple learned barrier looks like
Train a small barrier network, put one drone at the origin and slide another around it. The black line is where
the network says `h = 0`, the dashed circle is the true collision distance.

![learned barrier](docs/02_learned_barrier.png)

### Demo 3: the trained model (`demos/03_results.py`)
Two scenes flown by four controllers, with the smallest distance between any two drones over time. The red dashed
line is the collision limit.

![trajectories](docs/03_trajectories.png)

The learned barrier `h` for one neighbour, next to the true collision circle. It learned a roughly circular safe
region without being given the formula; its boundary sits slightly outside the true circle, which is the cautious bias.

![learned barrier h](docs/03_barrier_h.png)

The policy flying the "meet in the middle" scene, with each drone's `h` next to it:

![learned policy](docs/03_learned_policy.gif)

### Demo 4: explainer GIFs (`demos/04_explainer_gifs.py`)

**The problem.** Without a safety layer every drone flies straight at its goal and they collide (red).

![no avoidance](docs/04_no_avoidance.gif)

**What the policy changes.** Light grey = go straight to the goal. Black = what the policy does. Near others the
drone slows down and sidesteps; once they have passed, the arrows match again.

![arrows](docs/04_arrows.gif)

**A remaining weakness.** Both controllers are collision-free, but the learned policy sometimes stops a drone short
of its goal.

![stall](docs/04_stall.gif)

## Background

- **Strike vs Guard:** a multi-drone game with two teams. The game layer decides what to do; the safety layer
  (this repo) decides what is safe to do.
- **CBF (control barrier function):** a function `h` with `h >= 0` meaning safe. Keeping `dot_h + alpha * h >= 0`
  keeps drones in the safe set.
- **GCBF+:** learns `h` and a policy with a graph neural network so it scales to many drones. This repo builds the
  same idea from scratch at small scale.
