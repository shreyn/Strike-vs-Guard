# Technical notes

A running list of the small fixes and key learnings from building this project.
Newest entries go at the bottom of each section. Not a tutorial: see the README for that.

## Setup and tooling

- **Lab code stays separate.** `external/AirStack` is a plain clone of the lab's repo and is ignored by git
  (`.gitignore`). My code only reaches it through `src/lab_imports.py`, which exposes the lab's
  pure-NumPy `cbf_filter` (no ROS or Isaac Sim needed, so it runs on a Mac).
- **The venv folder is `.venv`** (with a dot, so `ls` hides it). Activate with `source .venv/bin/activate`,
  or run `.venv/bin/python ...` directly. A venv has absolute paths inside it, so moving the project
  folder breaks it: delete and recreate it.
- **Obsidian Git auto-commits the vault.** If `git push` says "fetch first", run
  `git pull --rebase --autostash` and push again.
- **Demo outputs.** Scripts write to `outputs/` (ignored, scratch). Figures worth showing are copied to
  `docs/` (committed).

## Graph and data (`src/graph.py`, `src/data.py`)

- **Direction of an edge.** `adjacent[i][j]` is True when drone *j* is within R of drone *i* (j sends
  information to i). `edge_feature[i, j] = p[j] - p[i]`, so `edge_feature[j, i]` is its negative.
- **Dense, not sparse.** `build_graph` keeps full `(N, N)` arrays and a mask instead of an edge list.
  Fixed shapes are simpler, and N is small. `edge_feature` holds arrows for every pair, including far
  ones; the `adjacent` mask is what decides which count.
- **Vectorizing the pairwise arrows.** `p[None, :, :] - p[:, None, :]` gives all arrows at once
  (broadcasting a size-1 axis). The self-pair `i == j` has arrow 0, so it must be excluded explicitly
  (`~np.eye(N, dtype=bool)`).
- **`make_labels` needs the diagonal set to `inf`** (`np.fill_diagonal(dist, np.inf)`) before taking the
  nearest neighbour. Otherwise every drone is "nearest to itself at distance 0" and everything is unsafe.
- **NumPy trap:** `np.append` returns a new array and does not change the old one. Collect points in a
  Python list and convert once at the end (see `sample_positions`).
- **Label balance matters.** With 4 drones in a 1.5 x 1.5 box, 85% of labeled drones were unsafe, so a
  network that always says "negative" got a near-zero loss while learning nothing. A 3 x 3 box gives
  roughly 67% safe / 33% unsafe. Always print the label mix before trusting a loss.
- **Labels are a simplification.** "Safe" means only "no collision right now, with a margin". It does
  not say the drone *can stay* safe (two drones just outside 2r flying at each other count as safe).
  The ḣ rule in `train.py` is what addresses this.

## Barrier network (`src/networks.py`)

- **Shape of the computation:** arrow (2) -> message MLP (32) -> masked sum over neighbours -> output MLP
  -> one h per drone. The same weights are used for every drone, so any N works.
- **The mask is what makes it a graph network.** `(messages * adj[:, :, None]).sum(dim=1)` zeroes the
  messages from non-neighbours before summing.
- **No ReLU after the last layer** of either MLP, otherwise h could never be negative.
- **The barrier network must NOT see the goal.** Safety depends on where the neighbours are, like
  `h = 10 - p` depends only on the wall. When the network was given each drone's arrow to its goal
  (`node_feature`), it learned a cheat: drones always move toward their goal, so "h grows as I near my
  goal" makes `dot_h > 0` for free and satisfies the CBF rule without looking at neighbours. Symptom:
  in `demos/02_learned_barrier.py` h stayed positive even for overlapping drones, and moving only the
  goal changed h as much as moving the neighbour did. The goal belongs to the *policy* (later), not to h.
  (`graph.build_graph` still computes `node_feature`; it is simply unused by `BarrierNetwork` for now.)

## Training (`src/train.py`)

- **Each step uses a fresh random scene**, otherwise the network memorizes one scene.
- **The chicken-and-egg problem** (h_next depends on the command u, and u should depend on h): solved
  by taking u from the lab's `cbf_filter` (go-to-goal, then filtered), which does not depend on the
  network. The network then learns an h that agrees with motion that is known to be safe.
- **`filter_velocities` returns a result object**, not an array. Use `.velocities`.
- **`go_to_goal(p, goals, v_max, slow_radius)`:** the 4th argument is the slowdown distance (default
  0.5), not the sensing radius R. Passing R silently changes the behaviour.
- **Do not put a margin on the ḣ rule.** The loss term is `relu(-(dot_h + alpha*h_now))`, i.e. require
  `>= 0`. With a margin (`>= gamma`), the loss demanded more than the teacher ever delivers: when the lab
  filter brakes a drone it brakes exactly to the limit, where `dot_h + alpha*h = 0`. To cope, the network
  made h large and flat everywhere, which erased the safe/unsafe boundary.
- **Keep the sign terms too.** Safe drones: `relu(gamma - h)`. Unsafe drones: `relu(h + gamma)`.
  Removing the safe-sign term made results worse in an ablation (`ḣ` rule alone: rule holds 73-76%,
  sign accuracy 72-85%; both terms: 86-92% and 82-89%).
- **Guard empty selections.** `h[mask].mean()` on an empty selection is `nan` and ruins every weight, so
  each loss term is only added `if mask.any()`.
- **One `alpha` is used for both** the lab filter (its formula barrier) and the loss (the network's h).
  They are different quantities. If results look odd, try separating them.
- **The network is not saved to disk.** Each run trains from scratch (a few seconds to a minute on CPU).

## Evaluating honestly

- **A low loss can mean nothing.** Compare with the dumb baseline (always predicting the majority label
  gives ~67% sign accuracy here) and look at the actual picture (`demos/02_learned_barrier.py`).
- **Sign accuracy and the CBF rule are different goals.** Measure both. An untrained network satisfies
  `dot_h + alpha*h >= 0` on only 2-17% of safe drones, so that number needs a baseline to mean anything.
  It can also be flattered by easy cases (far-apart drones, where h barely changes in one step).
- **Seeds disagree.** Two seeds often gave opposite conclusions. Compare variants on several seeds
  (`random.seed`, `np.random.seed`, `torch.manual_seed`) before drawing a conclusion.
- **The h = 0 boundary is the real test.** After the fixes, it closes around the other drone between
  roughly 0.4 and 0.85 (collision is at 2r = 0.6). It is egg-shaped, not a circle, and the learned h
  carries no guarantee (PDF section 3.6).
- **The learned h is small (about +/-0.1).** Anything compared with it (alpha*h, margins like gamma)
  has to be on a similar scale.
