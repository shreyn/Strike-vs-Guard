# Technical notes

What the code does now, what was found, what was tried that did not work, etc.

**Contents**
1. [What the code is now](#1-what-the-code-is-now)
2. [Results](#2-results)
3. [Key findings (what made it work)](#3-key-findings-what-made-it-work)
4. [What was tried and did not work](#4-what-was-tried-and-did-not-work)
5. [Open problems and next steps](#5-open-problems-and-next-steps)
6. [Details and gotchas](#6-details-and-gotchas)

---

## 1. What the code is now

**The goal:** drones fly to their goals without colliding. A learned barrier `h` says how safe each drone is
(`h >= 0` is safe). A small neural network, the **policy**, outputs each drone's velocity command.
Setting: 2D single-integrator drones (`p_next = p + u * dt`), N = 4, collision distance 2r = 0.6.

**The pipeline has two phases.** Run both with `python train_policy.py <seed>`.

```
Phase A  train h            (src/train.py)          h learns safe / unsafe, using the lab's CBF filter for motion
            |  then FREEZE h
Phase B  train the policy   (src/train_policy.py)   the policy copies a "teacher" built from h
            |
         evaluate           (src/evaluate.py)       fly whole episodes, count collisions and goals reached
```

**The teacher** (`src/teacher.py`) turns h into a command: for each drone, the command closest to
go-to-goal that obeys the CBF rule `dot_h + alpha * h >= 0`.
1. `barrier_gradient` asks PyTorch for `dh_i/de_ij`, how h changes when the arrow `e_ij = p_j - p_i` to a neighbour moves.
2. An arrow changes at rate `u_j - u_i`, so `dot_h_i = sum_j grad_ij . (u_j - u_i)`.
3. Hold the neighbours' commands fixed: the rule becomes one straight line `a . u_i >= b` on my own command.
4. `teacher_commands`: keep go-to-goal if it already obeys the line, otherwise slide it the shortest way onto the
   line, then cap the speed at `v_max`.

(Same idea as the wall example, `h = 10 - p` gives `u <= alpha * (10 - p)`, but in 2D and with a learned h.)
Hand check: head-on pair, h = 0.64, alpha = 1 gives u0x = -0.68; the code gives -0.68.

**Files that are used**

| File | What it does |
|---|---|
| `graph.py` | `build_graph`: arrows between drones, neighbour mask (within R), goal arrow |
| `data.py` | `sample_positions`, `make_labels` (safe / unsafe from the distance formula, used for phase A only) |
| `sim.py` | `go_to_goal` (the nominal controller), `simulate` (used by demo 1) |
| `lab_imports.py` | reaches the lab's NumPy `cbf_filter` in `external/AirStack` (never committed) |
| `networks.py` | `AttentionBarrierNetwork` (h) and `AttentionPolicyNetwork` (policy) are the ones used |
| `train.py` | phase A: `train(...)` trains h; takes `net=` so it can train the attention h |
| `teacher.py` | the teacher described above |
| `train_policy.py` | phase B: `train_policy(...)` copies the teacher with h frozen (`freeze_h=True`); `sample_scene` makes the training data |
| `policy_utils.py` | `command` (speed cap), `policy_controller` (wraps the policy as `controller(p, goals)`) |
| `evaluate.py` | `evaluate`, `random_scenes`, `antipodal_scenes`, `baselines` |
| `rollout.py` | `min_distance` is used (evaluation and plots) |
| `../demos/viz_common.py` | shared helpers for demos 3 and 4: load or train the model, `fly`, the controllers |

**Files and code that exist but are NOT used** (kept for reference, marked in the code as not used):
`BarrierNetwork` and `PolicyNetwork` in `networks.py` (the first versions, section 4); `rollout`,
`make_labels_rollout` in `rollout.py`, `next_graph` in `policy_utils.py`, and the `freeze_h=False` branch in
`train_policy.py` (all for joint training, section 4). `demos/02_learned_barrier.py` still uses the old
`BarrierNetwork`.

**Two networks, both use attention** (a weighted sum where the network learns the weights, PDF eq. 6)
- **h** (`AttentionBarrierNetwork`): sees only the arrows to neighbours, never the goal (see 6).
- **Policy** (`AttentionPolicyNetwork`): sees the arrow to each neighbour **and that neighbour's go-to-goal
  command**, plus its own go-to-goal command. Output = go-to-goal + a correction. The last layer starts at
  zero, so it starts as plain go-to-goal, and a drone with no neighbours gets exactly zero correction.

**Training data** (`sample_scene` in `train_policy.py`): random box size (small boxes are crowded), and 25%
"everyone meets in the middle" scenes. The hard case has to be in the data or the policy never learns it.

---

## 2. Results

N = 4, r = 0.3, alpha = 1.0, 5 seeds, 60 episodes each, 12 s episodes.
"Collision-free" = no two drones ever closer than 2r. "Reached" = drones within 0.15 of their goal at the end.

| Controller | Random: collision-free | Random: reached | Meet-in-the-middle: collision-free | Meet-in-the-middle: reached |
|---|---|---|---|---|
| go-to-goal (no avoidance) | 2-8% | 100% | 0% | 100% |
| lab CBF filter (the bar to match) | 100% | 90% | 100% | 96% |
| **learned policy** | **92-100%** | 48-61% | **100%** | 77-100% |

- **Safety matches the lab filter.** Goal-reaching on random scenes does not (section 5).
- The teacher on its own gives about the same numbers, so the student copies it well.
- Caveats: small test (4 drones, 2D, simple dynamics); h is learned so there is no guarantee (PDF 3.6);
  the numbers were measured before the final cleanup (no code behaviour changed in it).
- Pictures: `demos/03_results.py` (trajectories of all four controllers, the learned h vs the true circle, the policy
  flying) and `demos/04_explainer_gifs.py` (four captioned GIFs, including a failure case). They write to `outputs/`;
  the ones shown in the README are copied to `docs/`.
- In the arrows GIF the policy slows to about 0.1-0.2 of full speed when drones meet in the middle (nominal speed is 1.0),
  then returns to about 0.85-0.9 once they have passed.

---

## 3. Key findings (what made it work)

1. **The student must SEE what the teacher depends on.** The teacher's braking depends on where a neighbour is
   *heading*; the first policy only saw where it *is*. Same picture, different right answer, so the student
   learned the average and braked half as hard as needed (head-on probe: teacher +0.25, student +0.62 inward speed).
   Fix: put the neighbour's go-to-goal command in the policy's input (`AttentionPolicyNetwork`), and let the
   teacher assume neighbours follow go-to-goal, so the target is a function of the input. GCBF/GCBF+ put neighbour
   velocities into the edge features for the same reason. This took the policy from about 7% to 97% collision-free
   in a first test.
2. **h must be able to pick out the NEAREST neighbour.** The true barrier is about the closest drone. A plain sum
   (`BarrierNetwork`) dilutes it with far-away neighbours. Attention (softmax weights) fixes it: sign accuracy
   82-89% -> 99-100%, and a teacher built on h 42% -> 97-100% collision-free.
3. **Freeze h while the policy learns.** Phase A trains h with the lab filter; phase B freezes it. This matches the
   PDF's Stage 1 ("pre-train, then freeze or lightly fine-tune").
4. **Teacher-copying, not penalties.** The policy copies the closest-safe command (PDF eq. 8, GCBF+) instead of
   trading off several loss terms (section 4).
5. **Train on the hard cases** (dense and meet-in-the-middle scenes).
6. **Judge by flying whole episodes**, not by loss or sign accuracy (section 6).

---

## 4. What was tried and did NOT work

Each item: what was done, what happened, why, and where the code is.

**4.1 Sum-aggregator barrier (`BarrierNetwork`, `networks.py`)**
It works as a safe/unsafe classifier (82-89% sign accuracy) but cannot focus on the nearest neighbour, so a
teacher built on it was only 42% collision-free. Replaced by `AttentionBarrierNetwork`. Kept (marked as the first
version) because demo 2 uses it.

**4.2 Policy that only sees neighbour positions (`PolicyNetwork`, `networks.py`)**
About 7% collision-free: it cannot see where neighbours are heading, so it learns the average answer (finding 1).
Replaced by `AttentionPolicyNetwork`. Kept, marked as not used.

**4.3 Soft-penalty training, "Option 2"** (code deleted)
Loss = sign terms + `w_rule * rule violation` + `lam * ||u - nominal||^2`, h and policy trained together. 18 runs
varying lam, w_rule and which drones the rule applies to: none was both collision-free and reaching goals.
- Small lam: drones sprint at the speed cap, about half *against* their goal (fleeing makes h grow, so the rule is
  met for free). Up to 100% collision-free, but 0-3% goals.
- Large lam: the policy barely deviates (about 99% goals, about 13% collision-free).

Why: a penalty is a soft trade-off, not "the closest command that satisfies the rule", so no weight lands on the
right command. This is the original GCBF's problem: the GCBF+ paper (PDF 3.4) says pulling the policy toward the
nominal controller conflicts with the CBF conditions. Lesson: I predicted a "freeze" failure (u = 0 satisfies the
rule trivially) but the drones fled instead. Look at what the drones actually do before naming a failure.

**4.4 Training h and the policy together (the `freeze_h=False` branch in `train_policy.py`)**
Uses rollout labels (`make_labels_rollout`, `rollout.py`) and the differentiable next graph (`next_graph`,
`policy_utils.py`). Results depended heavily on the seed (random scenes 45-73% collision-free) and h DRIFTED: while the
student still collided, the rollout labels turned more starts into "unsafe/doomed" and h degraded (teacher on seed
2: 92% -> 62% collision-free). 10000 steps did not help. Fixed by freezing h. Code kept, marked as not used.

**4.5 Making the student fit better without changing its input**
More capacity, more training, a non-squared norm loss, weighted losses and denser data each helped a little, but not on
the meet-in-the-middle case. The cause was the hidden neighbour heading (finding 1), not the training recipe.

**4.6 The barrier network seeing the goal**
It learned a cheat: drones always move toward their goal, so "h grows as I near my goal" makes `dot_h > 0` for
free. Symptom: in demo 2, h stayed positive even for overlapping drones. The goal belongs to the policy, not to h.

**4.7 A margin on the rule (`dot_h + alpha*h >= gamma`)**
The loss demanded more than the teacher ever delivers (the lab filter brakes exactly to the limit, where
`dot_h + alpha*h = 0`). The network answered by making h large and flat, which erased the safe/unsafe boundary.
Use `>= 0`.

**4.8 Larger alpha for more goal-reaching**
alpha = 2.0 and 2.5 reach more goals, but the policy collides again and results swing by seed (alpha 2.5: 8%-97%
collision-free; alpha 2.0: 72-95%). alpha = 1.0 is the reliable setting.

---

## 5. Open problems and next steps

- **Liveness (goal-reaching): 48-61% on random scenes vs 90% for the lab filter.** The teacher has the same gap, so
  it comes from the barrier being cautious (the learned h's zero line sits about 0.08 outside the true collision
  circle; see `03_barrier_h.png`), not from copying. Drones can stop short of their goals (PDF 5.4 describes this kind
  of stalling). Some random goals also sit within 2r of each other, so not every goal is reachable at all.
  Not yet tried: alpha about 1.5, a small safety margin in the teacher, a rotational bias or priorities in the
  nominal controller (PDF 5.4), light fine-tuning of h after the freeze, larger N.
- **Not the full GCBF+ loop.** h is frozen during phase B. That is a legitimate GCBF+ stage, not joint training.
- **I have not read the GCBF/GCBF+ source code.** The comparisons above come from the PDF and my memory of the papers.
- **The research question** (the advisor's): the game layer (HJB) does not know how much the safety layer will alter its
  action (PDF 5.5 "deviation as disturbance", section 12 item 1). For that, GCBF is a black box with known
  properties. Next experiment: one Striker vs one Guard with the lab filter as the safety layer.

---

## 6. Details and gotchas

### Setup and tooling
- **Lab code stays separate.** `external/AirStack` is a plain clone of the lab's repo, ignored by git. My code only
  reaches it through `src/lab_imports.py`, which exposes the lab's pure-NumPy `cbf_filter` (no ROS or Isaac Sim, so it
  runs on a Mac).
- **The venv folder is `.venv`** (with a dot, so `ls` hides it). Activate with `source .venv/bin/activate`, or run
  `.venv/bin/python ...` directly. A venv has absolute paths inside it, so moving the project folder breaks it.
- **Obsidian Git auto-commits the vault.** If `git push` says "fetch first", run `git pull --rebase --autostash`.
- **Demo outputs.** Scripts write to `outputs/` (git-ignored scratch). Figures worth showing are copied to `docs/` (committed).
- **zsh does not split an unquoted `$var`** into separate arguments (bash does). Use `bash -c` or an array in loops.
- **Checkpoints** are in `outputs/checkpoints/` (`policy_seed<seed>_a<alpha>.pt`, written by `train_policy.py`). The demos
  use `policy_seed0_a1.0.pt` and train it if missing. `checkpoints/old/` holds files from earlier experiments (`gcbf_seed*`).

### Graph and data (`graph.py`, `data.py`)
- **Direction of an edge.** `adjacent[i][j]` is True when drone *j* is within R of drone *i* (j sends information to i).
  `edge_feature[i, j] = p[j] - p[i]`, so `edge_feature[j, i]` is its negative.
- **Dense, not sparse.** `build_graph` keeps full `(N, N)` arrays and a mask instead of an edge list. Fixed shapes are
  simpler and N is small. `edge_feature` holds arrows for every pair; the `adjacent` mask decides which count.
- **Vectorizing the arrows.** `p[None, :, :] - p[:, None, :]` gives all arrows at once. The self-pair `i == j` has arrow
  0, so it must be excluded (`~np.eye(N, dtype=bool)`).
- **`make_labels` needs the diagonal set to `inf`** (`np.fill_diagonal(dist, np.inf)`) before taking the nearest
  neighbour. Otherwise every drone is "nearest to itself at distance 0" and everything is unsafe.
- **NumPy trap:** `np.append` returns a new array and does not change the old one. Collect points in a Python list
  and convert once (see `sample_positions`).
- **Label balance matters.** With 4 drones in a 1.5 x 1.5 box, 85% of labeled drones were unsafe, so a network that
  always says "negative" got a near-zero loss while learning nothing. A 3 x 3 box gives roughly 67% safe / 33% unsafe.
  Always print the label mix before trusting a loss.
- **Labels are a simplification.** "Safe" only means "no collision right now, with a margin". The `dot_h` rule in
  `train.py` is what addresses staying safe.

### Barrier network (`networks.py`)
- **Shape:** arrow (2) -> message MLP (32) -> masked weighted sum over neighbours -> output MLP -> one h per drone.
  The same weights are used for every drone, so any N works.
- **The mask is what makes it a graph network.** Non-neighbours are masked out of the attention (and out of the sum in
  the old version) before summing.
- **No ReLU after the last layer** of either MLP, otherwise h could never be negative.
- **h must NOT see the goal** (see 4.6). `graph.build_graph` still computes `node_feature`; h ignores it.
- **The learned h is small (about +/-0.1).** Anything compared with it (alpha*h, margins like gamma) has to be on a
  similar scale.

### Training h (`train.py`)
- **Each step uses a fresh random scene**, otherwise the network memorizes one scene.
- **The chicken-and-egg problem** (h_next depends on the command u, and u should depend on h): solved by taking u from
  the lab's `cbf_filter`, which does not depend on the network.
- **`filter_velocities` returns a result object**, not an array. Use `.velocities`.
- **`go_to_goal(p, goals, v_max, slow_radius)`:** the 4th argument is the slowdown distance (default 0.5), not the
  sensing radius R. Passing R silently changes the behaviour.
- **Loss terms:** safe drones `relu(gamma - h)`, unsafe drones `relu(h + gamma)`, and the rule `relu(-(dot_h + alpha*h))`
  on safe drones. Dropping the safe-sign term was worse in an ablation (rule alone: rule holds 73-76%, sign accuracy
  72-85%; both terms: 86-92% and 82-89%).
- **Guard empty selections.** `h[mask].mean()` on an empty selection is `nan`, so each term is added only `if mask.any()`.
- **One `alpha` is used for both** the lab filter (its formula barrier) and the loss (the network's h). They are
  different quantities. If results look odd, try separating them.

### Policy and speed (`policy_utils.py`, `train_policy.py`)
- **Cap the policy's speed.** `command()` clamps `||u|| <= v_max`, as the lab filter does. Without a cap the correction
  can be arbitrarily large.
- **The learning rate decays to 0** (cosine schedule), which settles the copy at the end of training.
- **A differentiable next graph** is needed only if gradients must flow from `h_next` into the policy. `build_graph` is
  NumPy, so `u.grad` stays `None` there. `next_graph` computes `edge + (u_j - u_i) * dt` in torch. Joint training only.

### Evaluating honestly (`evaluate.py`)
- **A low loss can mean nothing.** Compare with the dumb baseline (always predicting the majority label gives ~67% sign
  accuracy here) and look at the actual picture.
- **Fly whole episodes.** Counting collision-free episodes and drones that reach their goal. Neither number means
  anything alone: "never collides" is easy if drones run away.
- **Sign accuracy and the CBF rule are different goals.** Measure both. An untrained network satisfies
  `dot_h + alpha*h >= 0` on only 2-17% of safe drones, and the number can be flattered by easy cases (far-apart drones).
- **Random starts often overlap already** (48% of 4-drone scenes in a 3 x 3 box). No controller can fix those, so
  `random_scenes` skips them. Without this the lab filter looked like it collided in 54% of episodes; with it, 100%
  collision-free is the real number.
- **Some random goals overlap** (within 2r), which no controller can satisfy. Be careful picking example scenes.
- **Seeds disagree.** Two seeds often gave opposite conclusions. Compare variants on several seeds (`random.seed`,
  `np.random.seed`, `torch.manual_seed`) before drawing a conclusion.
- **The h = 0 boundary is the real test of h.** It closes around the other drone, roughly circular and a little bigger
  than the true collision circle (2r = 0.6). The learned h carries no guarantee (PDF 3.6).
