## Graph
**graph.py:**
- build_graph: adjacency matrix
	- adjacent$[i][j]$ is true when drone ${}j{}$ is within ${}R{}$ of drone ${}i{}$
	- edge_feature${}[i, j] = p[j] - p[i]{}$: relative position
	- node_feature: arrow to goal
## Data
**data.py:**
- sample_positions: makes random points within 2d box
- make_labels: labels each drone by its nearest neighbor: 
	- -1 (unsafe): closer than 2r
	- +1 (safe): farther than 2r + margin
	- 0 (ignored): in between
## Network for h
**networks.py:**
1. message MLP: reads each neighbors arrow, converts to 32 numbers
2. masked sum: adds messages from neighbors only
3. output MLP: turns sum into one ${}h{}$ per drone

Key finding: **Keep goal out of h!**
- When network say goal arrow, it cheated!
	- Drones always move toward goal, so "h grows as I near goal" makes ${}\dot{h} > 0{}$ for free, doesn't even look at neighbors
- Safety should only depend on neighbors
## Training
*finds params so network's output behaves like a desired h*
**train.py**:
One training step:
1. Make a new random scene (positions and goals)
2. Build the graph and labels
3. Run network -> ${}h_{now}{}$
4. Get safe commands: desired from go_to_goal, passed through cbf_filter
5. Move one step, rebuild graph, run network again to get ${}h_{next}{}$
6. Use finite difference to compute ${}\dot{h} \approx \frac{h_{next}-h_{now}}{dt}{}$
7. Compute loss, let Adam nudge weights

### Loss
1. **safe drones**: relu(gamm-h):  ${}h \geq \gamma{}$
2. **unsafe drones**: relu(h + gamma): ${}h \leq -\gamma{}$
3. **safe drones + barrier rule**: relu($-(\dot{h} + \alpha*h))$

## Policy
*${}h_{\theta}{}$ tells us how safe a situation is. It doesn't move any drones*
- the filter moves the drones, but that is a massive QP
**Idea: we train a student network ${}\pi_{\phi}{}$ that does what the QP does, but reads only the local graph.**
1. **Teacher:** (training): all positions -> (learned) h -> safe command
2. **Student**: (flight): my local graph -> ${}\pi_{\phi}{}$ -> safe command

### Student policy ${}\pi_{\phi}{}$
$$
\pi_{\phi}(z_{i}) = \pi^{nom} (x_i) + \pi^{NN}_{\phi}(z_{i})
$$
- ${}\pi^{nom}(x_{i}){}$: desired velocity (from go_to_goal)
	- Fixed (no weights)
- $\pi^{NN}_{\phi}(z_{i}):$ network that reads local graph ${}z_{i}{}$, outputs **correction**
- Sum is the command the drone executes
	- If there are no neighbors, the correct behavior = desired

### Rollout
Run drone a few steps forward, with the controller it uses. Check if it is safe.
Labels:
- Unsafe: -1: Already overlapping at the start
- Safe: +1: Never colliding during the rollout
- Ignored: 0: Not colliding at start, but colliding later
*Labels improve as policy improves => pulls h and policy up together*

### Training
**One training loop that trains both networks at once**
**At each round, policy picks commands, h scores the result, then a single combined loss pulls both networks the right way.**

One round of the loop:
1. Random scene (drones, goals)
2. Policy picks commands:
	- nominal = go_to_goal
	- u = policy(graph, nominal)
3. Move one step, NOW USING u FROM POLICY, get h_next
	- Compute ${}\dot{h}{}$ with finite difference
4. Get labels from rollout
	- Again, use policy as controller, use make_labels_rollout
5. One combined loss:
	- h part: same 3 rules (safe, unsafe, barrier rule)
	- policy part: violation relu(-(${}\dot{h} + \alpha(h){}$))
		- But now its gradient flows back through ${}h_{next}{}$ into u
		- Plus small penalty ${}||u - nominal||^2{}$: min-deviation (if not, policy could just stand still)
6. One optimizer step (updates both networks)

Rationale:
- No filter formula! policy's commands drive motion
- Labels from rollout with policy






**NEW:**
## Teacher
*We have h (danger meter for each drone). But h alone doesn't move a drone*
We need a command for each drone, that satisfies:
1. ${}\dot{h} + \alpha(h) \geq 0{}$: drone never slides into unsafe region
2. ***Be as close as possible to "go to my goal"***: min deviation

*How do we get ${}\dot{h}{}$ without a formula for h?*
We know:
1. ${}h{}$ depends only on the arrows from a drone to its neighbors
2. An arrow changes at the rate (neighbor's velo - my velo)
	- If neighbor moves towards me, or I move toward them, the arrow shrinks
Pytorch can tell us how much h changes when an arrow is nudged (gradient)
- Chain rule: multiply gradient by how fast each arrow is changing, add over all neighbors => get ${}\dot{h}{}$

I assume the neighbor's commands are fixed. The only unkown is my command
Rule then becomes "my command must lie on one side of aline"

Final answer:
- If go-to-goal already satisfies rule, the teacher keeps it
- If not, teacher slides the command the shortest possible distance onto the line (projection)
- Finally, it caps the speed at the maximum

## Attention Barrier Network
In original barrier network, we treated all neighbors equally (added them up)
*But the true barrier only cares about the closest neighbor!*
=> **Attention:** weighted sum, where network chooses the weights

For each neighbor, the network learns a **score**: how much should I care abou tthis one?
- Then softmax: turns scores into probabilities

**AttentionBarrierNetwork:**
1. message_mlp: arrow to each neighbor (2) -> 32 numbers
2. score: each neighbor's 32 numbers becomes one score
3. softmax over neighbors, gives weights (non-neighbors get masked out)
4. value: 32->32 transformation
5. weighted sum of those, using weights
6. output_mlp: turns result into one number: h

## Policy network
*The teacher works, but it needs h, gradient, etc*
We want a small network (student) that is trained to copy the teacher.

Input: graph, each drone's go-to-goal command
Output: command for each drone: go-to-goal + correction
- when no one is near, correction = 0 => command = go-to-goal command

**AttentionPolicyNetwork**
1. Attention: same as above, focuses on nearest neighbor
2. ***It also sees each neighbor's go-to-goal command***
	- Now the neighbor's message is 4 numbers: arrow to them, plus where the neighbor is trying to go
	- *Why?* Suppose a neighbor is 1 meter away
		- If flying towards me, I have to brake hard
		- If flying away, I don't need to react
		- The teacher knows this structure (it uses neighbor's velocities)

## Training
### Training h alone (train.py)
- uses filter to supply commands, while h learns safe or unsafe + rule

### Training policy to copy student (train_gcbf.py)
Each step:
1. Make a random scene
2. For a batch of 16 scenes, ask teacher (using the fixed h) what the answer is
3. Ask policy the same question
4. Loss = squared difference of those two answers
5. Nudge policy's weights to shrink that gap
6. Repeat 3000 times

Original plan: joint training (h and policy together). ***But didn't work well:***
- Student 