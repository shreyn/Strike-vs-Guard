Table of Contents:
[[#Fundamentals]]
[[#Game Setup]]
[[#GCBF, GCBF+]]
[[#Game-Theoretic Modeling]]
[[#Safety Layer for the Adversarial Setting]]
[[#Opponent World Models and Intent Recognition]]
## Fundamentals
**State** ${}x{}$: vector that describes a drone at this instant. 
- In 2D:
	- Position ${}p = (p_{x}, p_{y}){}$
	- Velocity ${}v = (v_{x}, v_{y}){}$
**Control** ${}u{}$: command that changes state over timer
- ${}u = \pi(s){}$
**Dynamics**: how control changes state
$$
\dot{x}= F(x,u), \quad \dot{x}= \frac{dx}{dt}
$$
- Given current state and control, how does state change?
1. Single Integrator (T0): velocity -> position
$$
\dot{p} = u, \quad ||u|| \leq v_{max}
$$
2. Double Integrator (T1): acceleration -> velocity -> position
$$
\dot{p}=v, \quad \dot{v}= u, \quad ||v||\leq v_{max}, \quad ||u|| \leq a_{max}
$$

### Control-Affine Dynamics
$$
\dot{x} = f(x_{i}) + g(x_{i}) u_{i}
$$
- ${}i{}$: index (which drone)
- ${}x_{i} \in \mathcal X{}$: state in state space
- ${}f{}$: **drift vector field**: how state evolves with no control
- ${}g{}$: **input matrix**: which directions the control can push the state
- ${}u_{i} \in U_{\tau(i)}{}$: control, in **admissible set**: all allowed commands
- ${}\tau(i) \in \{ S, G \}{}$: team label (Striker or Guard)

T0: ${}x = p{}$, ${}f=0{}$, ${}g= I{}$.
T1: ${}x= (p,v)\in \mathbb{R}^4{}$ in 2D: 
$$
\dot{x} = \begin{bmatrix}
v \\
0
\end{bmatrix} + \begin{bmatrix}
0 \\
I_{2}
\end{bmatrix} u
$$ 
### Asymmetric Teams
Strikers and guards have speed and acceleration limits: ${}v_{S}, v_{G}, a_{S}, a_{G}{}$.
$$
\rho = \frac{v_{G}}{v_{S}} < 1, \quad N_{S} < N_{G}
$$
- ${}N_{S}, N_{G}{}$:  team sizes

### Information Structure
Motion-capture system measures every drone. 
Assumptions:
1. Full State: everyone's position and velocity are measured.
	- Doesn't reveal the enemy's **intent**: can't see what they plan
2. Symmetric Information: both teams get the same data (no sensing advantage)
3. Simultaneous moves every ${}\Delta t{}$: can't see enemy command before choosing
4. Latency ${}\delta{}$ and noise: data arrives late, which noise

## Game Setup
### Two drones meet
Drone ${}i{}$ and ${}j{}$ have **collided** if 
$$
||p_{i}(t) - p_{j}(t) || \leq d_{c}
$$
- ${}d_{c}{}$: **collision distance**
- After a collision, both drones are removed. 
Leaving the arena also counts as a loss.
### Tunneling
*The simulator can miss collisions!*
- Computer checks positions every ${}\Delta t{}$ seconds
- Two fast drones can pass through the collision distance between two checks

**Fix**: Compute the closest approach within the step
- Let ${}\Delta p{}$ be the position of B relative to A, ${}\Delta v{}$ be the relative velocity
- Treat ${}\Delta v{}$ as constant during the time step. Therefore, after time ${}\tau{}$, the separation is ${}\Delta p + \Delta v \tau {}$

- We want ${}\tau{}$ that minimizes this => set derivative of squared distance to zero:
$$
\frac{d}{d\tau}
 ||\Delta p + \Delta v \tau ||^2 = 2 \Delta v^T (\Delta p + \Delta v \tau) = 0 \quad \Rightarrow \tau = -\frac{\Delta p ^T \Delta v}{||\Delta v||^2}
$$
	- Might fall outside of step, so we clip it to interval ${}[0, \Delta t]{}$
- Result: ${}\tau^*{}$. Use this to check collisions. 

### Arrival, Outcome
**Arrival**: a Striker enters the target region ${}\mathcal T{}$.
- Counted, drone leaves game
Let ${}A(t){}$ be number of arrivals by time ${}t{}$. Match ends:
1. If ${}A{}$ reaches ${}M{}$ (number of arrived drones needed to win) before time limit ${}T_{max}{}$, Strikers win (${}J = +1{}$). 
2. Else: Guards win (${}J = -1{}$).
So *delay helps the Guards!

### Attrition Budget
*How many drones can each side afford to lose?*
Let ${}B_{S}{}$ be the **attrition budget**.
$$
B_{S} = N_{S}- M
$$
From guards side, they must stop 
$$
K_{G} = N_{S} - M + 1
$$
Strikers. 
- Then only 1 striker can arrive, which is < M.

If the Guards can only stop Strikers by ramming, they need ${}N_{G}\geq K_{G}{}$.

### Parameters
Must be fixed first:
- Teams and goal: ${}N_{S}, N_{G}, M{}$
- Time and space: ${}T_{Max}{}$, target, arena, obstacles
- Physics: ${}d_{c}{}$, speed and acceleration limits
- Edge cases: do Strikers leave after arrival, how are accidents scored, etc

## GCBF, GCBF+
### Drone and a wall
Hitting a wall is a pure loss.
Suppose the wall is 10m away
- Create a number ${}h(x){}$ that says how safe we are:
$$
h(p) = 10-p
$$
	 - (distance left to wall)
 - Therefore, set of states with ${}h \geq 0{}$ is the **safe set**: ${}\mathcal{C} = \{ x : h(x) \geq 0\} {}$.
	 - Goal: **forward invariance**: if you start inside ${}\mathcal C{}$, you stay inside forever.

We want a rule that slows us down gradually: 
$$
\dot{h} \geq -\alpha(h)
$$
- **Extended class-K function**: ${}\alpha{}$: function that is strictly increasing, ${}\alpha(0) = 0{}$.
	- Ex: ${}\alpha(h) = h{}$.

For the wall: ${}\dot{h} = -\dot{p} = -u{}$. 
$$
-u \geq -(10-p) \Rightarrow u \leq 10-p
$$

**Control Barrier Function (CBF)**: ${}h{}$ is a CBF if, from every state, some allowed command satisfies: 
$$
\sup_{u \in \mathcal U} [\dot{h}(x,u) + \alpha(h(x))] \geq 0
$$
- *Using my best possible command, can i meet the requirement?*
- Each command gets a **score**: ${}\dot{h} + \alpha(h){}$ (rearranged)
	- score of zero or more is good
- Take the max score of all possible commands, in all states

*There are two voices*:
1. **Nominal Controller**: *what you would do if nothing was in the way*: ${}u^{nom}{}$.
2. **Barrier Rule**: says what is safe.
Safety filter sits in between them: *Send the safe command that is **closest** to the one you wanted*
- "Closest": smallest squared distance: 
$$
u^* = \arg \min_{u \in U} ||u - u^{nom}||^2, \quad \text{subject to } \quad \dot{h}(x,u) + \alpha(h(x)) \geq 0
$$
	- Quadratic program (QP): objective is quadratic in ${}u{}$, constraints are liniear in ${}u{}$.
In 2D:
- set of passing commands is a half-plane
- The filter projects the desired command onto the half-plane
With 2 walls:
- now just have 2 constraints, command must pass both
- Each new danger is one more linear inequality
- If no command passes all rules: QP is infeasible
- If closest safe command is zero: deadlock

### Many Drones
The wall was fixed, so ${}h{}$ only depended on one drone.
Now the "wall" is another drone that moves, has its own commands.

Let drones ${}i{}$ and ${}j{}$ have positions ${}p_{i}, p_{j}{}$. Distance is ${}||p_{i} - p_{j}||{}$, collision distance is ${}d_{c}.{}$
$$
h_{ij} = ||p_{i} - p_{j}|| - d_{c}
$$
- positive when apart, zero at contact, negative if collided

**Closing rate:** ${}\dot{h_{ij}}{}$: *how fast is the "room left" changing?*
- T0: ${}\dot{p_{i} = u_{i}}{}$. 
- Let ${}e = \frac{p_{i}-p_{j}}{||p_{i}-p_{j}}{}$ be the unit vector in the direction from ${}j{}$ to ${}i{}$.
$$
\dot{h_{ij}}= e^T(u_{i}-u_{j})
$$
	- *measures how much of the relative velocity ${}u_i - u_j{}$ lies along the line joining the drones.*
		- Motion along that line changes the gap

Plugging into barrier rule ${}\dot{h}\geq -\alpha(h){}$, where ${}\alpha(h) = h{}$:
$$
e^Tu_{i} - e^Tu_{j} \geq -\alpha(h_{ij})
$$
- **Key Idea**: *Even if drone i picks its own ${}u_{i}{}$ perfectly, it can still break the rule (drone j may choose a ${}u_{j}$ that closes the gap*
	- ***When the other drone is an enemy, its ${}u_{j}{}$ is unknown!***

Solution: split it evenly.
- Drone ${}i{}$ promises its own approach speed is at most ${}\frac{1}{2} \alpha(h_{ij}){}$: 
$$
e^T u_{i} \geq -\frac{1}{2}\alpha(h_{ij})
$$
- Drone ${}j{}$ does the same. 
$$
-e^T u_{j}\geq -\frac{1}{2} \alpha(h_{ij})
$$
- *Only works for teamates! Both sides have to keep their promise.*
But this is only feasible for two drones.

**Idea 1**: learn ${}h{}$ with a neural network.
- reads every drone's state, outputs one safety number: ${}h(x_{1}, x_{2}, \dots, x_{N}){}$
- Problems:
	1. Fixed input size: network for 8 drones can't accept 100 drones
	2. Order dependence: order of input matters, even though swarm didn't change at all

**Idea 2**: only look at what's nearby.
- Given each drone its own ${}h_{i}{}$, built only from what that drone can see within a radius ${}R{}$.
	- Difference from pairwise CBF: one ${}h_{ij}{}$ belonged to pair. Now, it belongs to a drone and everything near it.

#### GCBF
***SUMMARY***:
- *h is a danger meter (<0 is unsafe).*
	- *For two drones, ${}h_{ij} = ||p_{i}-p_{j}||-d_{c}{}$*
- *In GCBF, the h is learned!*
	- *Each drone i gets its own ${}h_{i}{}$, produced by the committee network from drone i's local graph.*
- *The rule: ${}\dot{h} + \alpha(h) \geq 0{}$*
	- *The closer to the edge, the more slowly you may approach it.*
	- *So h only tells us what commands are allowed*
	- *Each command u gets a score ${}\dot{h} + \alpha(h){}$, and its allowed if score ${}\geq 0{}$*
- *Now we have a set of allowed commands*
	- *the QP finds the allowed command closets to the desired command*
- *But with many drones, one drone's safe command depends on all drones' wishes.*
	- *Centralized!*
- => **Imitation learning:** *Train a student that imitates the QP*
	- *Teacher (Centralized QP): All wishes -> One big QP -> All commands*
	- *Student (one per drone): Own local graph -> student network -> own command*
	- 

Graph: collection of nodes and edges. 
For drone ${}i{}$:
- Nodes: drones, plus obstacles
	- Node feature: type tag ("drone" / "obstacle point")
- Edges: arrow ${}j\to i{}$ exists if ${}j{}$ is within distance ${}R{}$ of ${}i{}$.
	- Edge feature ${}z_{ij}{}$: relative position ${}p_{j} - p_{i}{}$, and, in T1, relative velocity ${}v_{j}-v_{i}{}$

Now we have a graph around drone ${}i{}$. We still need to create a single number ${}h_{i}{}$ from it.
$$q_{ij} = \psi_1(z_{ij}), \qquad q_i = \sum_j \underbrace{\operatorname{softmax}(\psi_2(q_{ij}))}_{w_{ij}}\;\psi_3(q_{ij}), \qquad h_i = \psi_4(q_i)$$
- each ${}\psi{}$ is a neural net
- **Basically a committee meeting**:
	1. Each neighbor speaks seperately. 
		- ${}\psi_{1}{}$ reads one edge, produces summary ${}q_{ij}{}$ of that neighbor. Each neighbor is handled alone, so number of neighbors doesn't matter.
	2. Each neighbor gets a rating of importance.
		- ${}\psi_{2}{}$ turns the summary into a score ${}s_{ij}{}$. 
		- A close drone heading straight at me should score higher.
	3. Scores become weights.
		- softmax makes weights positive, sum to 1:  ${}w_{ij} = \frac{e^{s_{ij}}}{\sum_{k}e^{s_{ik}}}{}$
	4. Each neighbor gives an opinion.
		- ${}\psi_{3}{}$ turns the summary into that neighbor's "safety opinion"
	5. Votes are blended by weighted sum: ${}q_{i} = \sum_{j}w_{ij} \psi_{3}(q_{ij}){}$
	6. Final reading: ${}\psi_{4}{}$ turns the blend ${}q_{i}{}$ into a single number ${}h_{i}{}$.

Solves all scaling problems (any number of neighbors, order of neighbors, any swarm size)

**${}\dot{h_{i}}{}$ now depends on drone ${}i{}$ and its neighbors:**
$$
\dot{h(\bar{x}_{\mathcal{N}_{i}})} = \sum_{j \in \mathcal{N}_{i}} \frac{\partial h}{\partial x_{j}} (f(x_{j}) + g(x_{j}) u_{j}), \qquad u_{j} = \pi_{j}(\bar{x}_{\mathcal{N}_{j}})
$$
- ${}\mathcal{N}_{i}{}$: neighborhood of ${}i{}$ (including ${}i{}$)
	- ${}\bar{x}_{\mathcal{N}_{i}}{}$: stacked list of their states.
- $\frac{\partial h}{\partial x_j}$ is how much $h$ changes if drone $j$'s state changes slightly.
- $f(x_j) + g(x_j)u_j = \dot x_j$ is how fast drone $j$'s state is changing
- The sum adds the contribution of every drone

**Problem:** ${}h_{i}{}$ is not smooth! So ${}\dot{h_{i}}{}$ is not defined at some points.
Ex:
- Drone ${}i{}$ has one neighbor ${}A{}$, with score ${}s_{A} = 2{}$, so ${}A{}$'s weight is ${}w_{A} = 1{}$.
- Now drone ${}B{}$ crosses radius ${}R{}$, joins the committee
	- Bad case: ${}B{}$ joins with score 0. ${}w_{A}$ becomes 0.88, ${}w_{b}{}$ becomes 0.12. 
		- Instantly, 12% of the vote moved to B, so ${}\dot{h_{i}}{}$ is a spike => safety rule is meaningless
	- Good case: B joins with score -10. ${}w_{B}{}$ is tiny, so ${}h_{i}{}$ barely moves.
*So we need a neighbor to enter and leave the committee silently.*

**Two topology conditions**:
1. Zero slope for far nodes.
	- gradient of ${}h{}$ wr.t. any node at distance ${}\geq R{}$ is zero.
		- changing a far away drone doesn't change ${}h_{i}{}$ at all.
2. Zero value for far nodes.
	- far drones contribute nothing to ${}h_{i}{}$ itself.
=> **at distance ${}R{}$, a neighbor's influence is zero in both value and slope.**
- *It doesn't immediately jump, it remains the same as within R => no jump and no kink*

**GCBF Definition**: A continuously differentiable ${}h{}$ is a GCBF if there exists an ${}\alpha{}$ and policies ${}\pi_{i}{}$ s.t., for any size, 
$$
\dot{h}(\bar{x}_{\mathcal{N}_{i}}) + \alpha(h(\bar{x}_{\mathcal{N}_{i}})) \geq 0
$$
with ${}\dot{h}{}$ computed above, and two topology conditions must hold.

**Problem: Student's rule involves other students!**
Ex: suppose two drones. Drone ${}i{}$ at ${}(0,0){}$, drone ${}j{}$ at ${}(5,0){}$ 
$$
\Rightarrow u_{i,x} - u_{j,x} \leq 4
$$
- Now the commands: ${}u_{i} = \pi_{\phi}(\text{graph of i}){}$, ${}u_{j} = \pi_{\phi}(\text{graph of j}){}$.
	- If student ${}i{}$ outputs 5, student ${}j{}$ outputs 1, then ${}5-1 = 4 \leq 4{}$. Good!
	- If student ${}i{}$ still outputs 5, but student ${}j{}$ outputs 0, then ${}5-0 = 5 > 4{}$. Bad!
- *Student i's answer is the same in both cases, but failed in the second case due to j's decision.*
- *Also, both students share the same network, same ${}\phi{}$*

##### Solution: Centralized Training, Decentralized Execution (CTDE)
**Centralized Training:**
- Train in a simulator (can see every drone)
	1. Put whole swarm in a situation
	2. Run the shared student on every drone's graph => we know ${}u_{i}, u_{j}{}$.
	3. Check each drone's rule using those actual commands.
	4. If a rule fails, nudge shared weights ${}\phi{}$ to reduce error.
		- **KEY: weights are shared, so one nudge changes both students' behaviors at once**

**Decentralized Execution:**
After training, copy the same trained ${}\phi{}$ onto every drone.
Each drone:
1. Build its own local graph from what is within radius ${}R{}$
2. Run ${}\pi_{\phi}{}$ to get its command.
3. Send the command. (nothing sent to any other drne)
***This works since during training, the rule was made to hold for everyone. So each drone can safely assume its neighbors will do their part, without being told!***
- pretty cool!

Assumption: All drones run the same ${}\phi{}$ (Cooperative)
- Adversarial part needs something different

##### Training Loss details
Skipped for now
*Basically: trains h to be positive on safe situations, negative on unsafe ones, while the student imitates the QP*


## Game-Theoretic Modeling
### Setup
**Game**: situation with:
1. Players: decision makers
2. Actions: what each player can choose
3. Interaction: result depends on everyone's choices together
4. Payoff: number saying how good the result is for each player
**Simultaneous:** all parties choose actions at the same time

**Zero-sum**: when one player's gain = the other's loss
$$
\text{payoff}_{S} + \text{payoff}_{G} = 0
$$
=> *One number describes both players:*
- ${}J{}$: payoff to Striker
- Then automatically, Guard's payoff is ${}-J{}$
$$
J(\pi_{S}, \pi_{G}) \text{ is maximized by the Striker, minimized by Guard}
$$
- ${}\pi_{S}{}$: policy for Striker team

**Markov game**: game played over time, what a state that summarizes the situation at each step
- **State**: ${}s_{k}{}$ at time step ${}k{}$: everything you need to know to continue the game from now on
$$
s_{k} = (\{ x_{i} \}_{i \text{ alive}}, \text{alive flags}, A_{k}, k)
$$
	 - $\{x_i\}_{i\text{ alive}}$: the state of every drone still alive (position, velocity).
	 - alive flags: a record of who is still in the game (who collided or already arrived).
	 - $A_k$: the number of arrivals so far. The Strikers need this to reach $M$.
	 - $k$: the time step. It matters because of the time limit $T_{\max}$
 - Markov property: future states only depends on current state and choices made now
	 - *earlier path of each drone doesn't matter*

**Transition step**: ${}s_{k } \to s_{k+1}{}$
1. Both teams choose joint actions (${}u_{S}, u_{G}{}$) simultaneously
2. Move each drone according to its dynamics
3. Remove colliding drones, record arrivals

**Game terminates:** when any of the following happens:
- the Strikers reach ${}A \geq M{}$
- time runs out (Guards win)
- all Strikers have left the game (all arrived, or all destroyed)

### Nash Equilibrium and Exploitability
**Best response**: suppose guard's policy ${}\pi_{G}{}$ is fixed and known. Now Striker faces an ordinary optimization problem (choose ${}\pi_{S}{}$ that gives the largest ${}J(\pi_{S}, \pi_{G}){}$).

**Nash Equilibrium:** a policy pair ${}(\pi^*_{S}, \pi^*_{G}){}$ where neither team can benefit by unilaterally changing its policy
- "unilaterally": one team changes, the other stays put
- Each policy is a best response to the other (neither side has a reason to change)
In zero-sum, the equilibrium policies are **minmax policies**: "I'll pick policy whose worst case is as good as possible"
- **Game value** ${}v^*{}$: payoff at equilibrium

**Exploitability**: *a score for how far from equilibrium a pair of policies is*
$$
\text{Expl}(\pi_{S}, \pi_{G}) = \text{max}_{\pi'_{S}} J(\pi'_{S}, \pi_{G}) - \text{min}_{\pi'_{G}} J(\pi_{S}, \pi'_{G}) \geq 0
$$
1. max: *how well could the best possible Striker policy do against the current Guard policy*
2. min: *how low could the best possible Guard policy push the payoff against the current Striker policy*
- **Nash condition**: Expl = 0

### Mixed strategies
Aka stochastic policy
**Pure strategy**: always picks the same action in the same situation
**Mixed strategy**: picks among actions with probabilities
- **Randomization**: makes you unpredictable, so there is nothing for the opponent to exploit
- **Theorem**: every finite zero-sum game has an equilibrium once mixed strategies are allowed
How to get randomness?
1. stochastic policy: network outputs a distribution over actions, drone samples from it
2. population of policies: keep several deterministic policies, pick one at random with set probabilities at start

### Two meanings of "optimal policy"
**Optimal in the equilibrium sense**: if it has low exploitability
- It seeks low exploitability
- It makes no assumption about the opponent
- It does not lose in the worst case
*Safe!*
**Optimal in the best-response sense**: if it maximizes your payoff against a specific known or observed opponent policy
- It can significantly outperform the equilibrium policy
- BUT: can be countered once the opponent changes its play
*Potentially profitable*

**Recommendation**: combine the two:
1. Use equilibrium policies as backbone
2. Fine-tune toward a specific opponent (only when there is strong evidence about how they play)
3. Always retain the ability to fall back to equilibrium policy

### Reach-avoid game
*From a given starting point, who wins?*
#### One-on-one reach-avoid game: from Striker perspective:
- Reach: get to target region ${}T{}$
- Avoid: don't get destroyed (collide with guard, hit obstacle, leave arena)

**State** ${}x{}$:
- joint state of the two drones
- In T0: positions ${}(p_{S}, p_{G}){}$

**Two scoring functions**:
*Note: negative means good for Striker, positive means bad*
1. **Target function** ${}l(x){}$: the reach part
$$
l(x) \leq 0 \iff p_{S} \in T
$$
	 - negative / zero when the Striker is inside the target
	 - Ex: ${}l(x) = ||p_S - c|| - r_T{}$
		 - Strikers distance to edge of target circle
2. **Constraint function** ${}g(x){}$: the avoid part
$$
g(x) > 0 \iff \text{collision, obstacle hit, boundary exit}
$$
	- For collision with Guard: ${}g(x) \geq d_c - ||p_S - p_G||{}$
*${}l \leq 0{}$ means "Striker is in target", and ${}g>0{}$ means "something has gone wrong"*

**Scoring one trajectory**:
*the Striker needs to find a time ${}\tau{}$ at which it is inside the target region, and before which it has never collided*.
1. At chosen time ${}\tau{}$, the Striker is in target (${}l \leq 0{}$).
2. At **every** earlier moment ${}s \leq \tau{}$, there are no collisions ${}(g \leq 0){}$
- Combining the two:
	- Let one specific path of the game (state over time) be ${}\xi(){}$
	- **Score:** 
$$
\text{max} \{ l(\xi(\tau)), \text{ max}_{s \in [0, \tau]} g(\xi(s))\}
$$
		- ${}l(\xi(\tau)){}$: how far we are from being in target at time ${}\tau{}$
		- ${}\text{max}_{s \in [0, \tau]} g(\xi(s)){}$: worst moment so far (biggest violation)
		- max: takes the worse of the two
			- *max is ${}\leq 0{}$ iff both entries are ${}\leq 0{}$*
				- "in the target at tau" and "never collided before"
			- => **score is ${}\leq 0{}$ exactly when the Striker wins along that path**

*But this is only for one fixed path, fixed ${}\tau{}$. Paths can depend on what both players do, and Striker can choose ${}\tau{}$*.


**Value function**: ${}V(x){}$: 
*starting from state ${}x{}$, what score can the Striker force, if the Guard plays as well as possible against it?*
1. Let Striker pick the best time ${}\tau{}$
 - Fix both player's controls. Then path ${}\xi{}$ from ${}x{}$ is determinded.
 - Striker only needs to arrive once, so it picks the best moment: 
$$
\min_{\tau\in[0,T]}\ \max\{\,l(\xi(\tau)),\ \max_{s\in[0,\tau]}g(\xi(s))\}.
$$
	- min: single best moment along path
2. Let both players choose controls
 - Path isn't fixed, the two players push the score in opposite directions (Striker wants as small as possible, Guard wants as large as possible)
$$V(x)=\inf_{\text{Striker}}\ \sup_{\text{Guard}}\ \min_{\tau\in[0,T]}\ \max\{\,l(\xi(\tau)),\ \max_{s\in[0,\tau]}g(\xi(s))\}$$
	- max{}: score of a path at time ${}\tau{}$
	- min: Striker picks the best time
	- sup_Guard: Guard picks the most damaging play
	- inf_Striker: Striker picks the play that is best given that.
2. Sign of V:
- ${}\{ V \leq 0 \}:{}$ Striker's winning region
	- Striker can reach the target without colliding, no matter how the Guard plays
- ${}\{ V > 0 \}{}$: Guard's winning region

*How do we actually compute V?*:
1. Discrete-time **Bellman equation**
2. Continuous-time **HJI equation**

**Bellman equation**:
*Split future into "now" and "everything after one step"*
$$V(x)=\max\{\,g(x),\ \min\{\,l(x),\ \min_{u_S}\max_{u_G}\,V(f(x,u_S,u_G))\}\}$$
- min max V(f()): "continue" option.
	- Striker picks a control, Guard picks the worst reply, look up the value of resulting next state
- min(l(x), continue): stop-or-continue choice
	- Striker either stops now (arrived, score l(x)) or continues
	- Takes the better (smaller) of the two
- max(g(x), ): avoid rule

**Hamilton-Jacobi-Isaacs (HJI) equation:**
$$\max\{\ \min\{\partial_tV+H(x,\nabla V),\ l(x)-V\},\ g(x)-V\}=0,\qquad H=\min_{u_S}\max_{u_G}\nabla V\cdot f(x,u_S,u_G).$$
- $\nabla V\cdot f$: rate at which V changes as state moves
	- H: rate under best play (striker minimized, Guard maximizes)
V is in exactly one of three situations:
1. Free region: ${}\partial_{t} V + H = 0{}$: *V is carried along the optimal play without changing*
2. Striker is at target: ${}V = l{}$: *Striker is better off stopping here*
3. Violation happened: ${}V = g{}$: *the constraint violation decides the value*

***SUMMARY:***
- ${}V(x,t){}$ *is a forecast: "from this situation, at this time, here is how the game ends if both sides play perfectly"*
	- Negative -> Striker wins
- HJI equation: statement that the value ${}V{}$ is a perfect forecast
	- ${}V{}$ can change for two reasons: ${}\partial_{t}V{}$ (clock), and ${}\nabla V \cdot f{}$ (motion)
	- Under perfect play they cancel: ${}\partial_{t}V + H{} = 0$
	- Exceptions: Striker is in target (${}V = l{}$) or violation happened (${}V = g{}$)


### Geometry with a Faster Striker
#### Dominance Region ${}\Omega_{G}(p_{S}, p_{G}){}$
Setup:
- T0: ${}\dot{p} = u{}$
- Striker speed ${}v_{S}{}$, Guard speed ${}v_{G}{}$, ${}\rho = \frac{v_{G}}{ v_{S}} < 1{}$
	- *Guard is slower!*
- ${}d_{c}{}$: collision distance

*For a point ${}p{}$ on a map, who gets there first?:*
- Striker needs to **reach** ${}p{}$:
	- distance ${}||p-p_{S}||{}$
	- time ${}\frac{||p-p_{S}||}{v_{S}}{}$
- Guard only needs to **come within ${}d_{c}{}$ of p**: (that is enough to ram a Striker sitting there)
	- distance ${}||p-p_{G}||-d_{c}{}$
	- time ${}{}\frac{||p-p_{S}||-dc}{v_{G}}{}{}$

**Guard's dominance region**: set of points where Guard is there no later than the Striker:
$${}{}\frac{||p-p_{G}||-d_{c}}{v_{G}}{}{} \leq {}\frac{||p-p_{S}||}{v_{S}}{}

$$
Multiply both sides by ${}v_{G}{}$, use ${}\rho{}$:
$$
\Omega_{G}(p_{S}, p_{G}) = \{ p : ||p-p_{G}|| - dc \leq \rho||p-p_{s}|| \}
$$
$$
\Omega_{S} = \mathbb{R}^n \setminus \Omega_{G}
$$

#### Apollonius circle
*Simplify: set ${}d_{c} = 0{}$*.
$$
\Rightarrow \Omega_{G} = \{  p : ||p - p_{G}|| \leq \rho ||p-p_{S}|| \}
$$
Square both sides:
$$
\Rightarrow ||p-p_{G}||^2 \leq \rho ^2 ||p-p_{S}||^2 \iff (1-\rho^2)||p||^2 - 2p \cdot (p_{G} - \rho^2 p_{S}) + ||p_{G}||^2 - \rho^2 ||p_{S}||^2 \leq 0
$$
Result is a disk ${}||p - c_{G}|| \leq r_{G}{}$, where 
$$
c_G=\frac{p_G-\rho^2p_S}{1-\rho^2},\qquad r_G=\frac{\rho\,\|p_G-p_S\|}{1-\rho^2}
$$

- for equal speed (as ${}\rho \to 1{}$), ${}r_{G} \to \infty{}$
- Bubble depends on distance: the closer the Striker comes, the smaller the bubble

#### Dominance regions with a faster Striker
Assumptions: both teams T0, ${}v_{S} > v_{G}{}$, no obstacles, no time limit.

1. A clear straight line means the Striker wins
	*If some target point ${}p^* \in T{}$ can be reached by a straight segment from $p_S$ that does not intersect ${}\Omega_{G}{}$, the Striker wins by flying that segment at full speed.* 
	***Proof***:
	- Pick a point ${}q{}$ on the segment. Striker reaches it at time ${}t = ||q-p_{S}|| / v_{S}{}$
	- In that time, Guard can have moved at most ${}v_{G}t = \rho||q-p_{S}||{}$ 
	- To collide at ${}q{}$, the Guard would need to get within ${}d_{c}{}$ of q, which takes at least ${}||q-p_{C}||-d{}$ of travel
	- But ${}q \not\in \Omega_{G}{}$ means ${}||q-p_{G}|| - d_{C} > \rho||q-p_{S}||{}$
		- So the **Guard is too far to reach q in time!**
	- This holds at every point of the segment, so the Striker is never caught
2. Being in ${}\Omega_{S}{}$ is not enough
	*Since ${}\Omega_S{}$ is not convex, ${}p^* \in \Omega_{}S{}$ alone isn't enough. A target point directly behind the Guard is in ${}\Omega_{S}{}$, but the straight path to it runs through the Guard*
	- The Striker can detour around the bubble
	- But a longer path now gives the Guard time to move too
3. Converse is hard
	*When, and with which strategy, can the Guard keep every path to T blocked? This is harder for a slow defender since ${}\Omega_{G}{}$ shrinks as the Striker approaches*

#### Strategic Corollaries
1. Pursuit is hopeless, interception only happens from the front
	- A Guard chasing a Striker loses ground at a rate at least ${}v_{S}- v_{G}{}$
	- => if a Striker has already passed a Guard, that Guard is effectively out of the fight
2. The bubble shrinks as the Striker closes in
	- Since ${}r_{G} \propto ||p_{G} - p_{S}||{}$
	- Favors **defense in depth**: outer layer that forces each Striker to commit to an axis early, and an inner layer as close to T
3. Numbers are the Guard's currency
	- Several Guards' bubbles can block every straight path of a Striker to T, even when no single Guard can
4. Speed is the Striker's currency
	- Striker can switch axis faster than a Guard can reposition
	- Striker always gets further than Guard does when it repositions
5. When Striker is faster, outcome is determined by current geometry

### Pairwise Outcomes and Matching
*A full team-vs-team game is too big to solve directly. Instead, cut it into one-on-one games, which can be solved with HJI.*

1. Pairwise outcome ${}w_{ij}{}$
	- For every Guard ${}i{}$, Striker ${}j{}$, ask: 
$$
w_{ij}(s)=\begin{cases}1&\text{Guard }i\text{ has a one-on-one strategy that stops Striker }j\text{, however }j\text{ acts}\\0&\text{otherwise.}\end{cases}
$$
	- => ${}w_{ij}{}$ = 1 when this pair's state lies in the Guard's dominance region (${}V>0{}$).
2. Draw a graph and count
	- Guards on left, Striker on right, line connecting wherever ${}w_{ij}=1{}$.
	- Matching: set of lines that share no endpoint (Each Guard is used once, each Striker is used once)
	- ${}\mu(s){}$: size of the largest matching
		- *Basically we want the largest number of Strikers covered by free Guards*
	- **Proposition (Matching Guarantee):** If every matched Guard plays its one-on-one winning strategy and ***the Guards do not interfere with each other***, then the Guards stop at least ${}\mu(s){}$ Strikers, however the Strikers play
$$
\mu(s) \geq K_{G} \implies \text{Guards win}
$$

Skipping rest of 4.6.


## Safety Layer for the Adversarial Setting
***The safety layer was built for friends. The strategy layer is built for enemies. When both are put on the same drone, three things go wrong:***
1. Enemy doesn't cooperate: the "split evenly" part of safety can't happen
2. Sometimes we want to hit an enemy
3. The two layers can disagree: game layer says something, safety layer says something else

***How do we make the safety layer work inside the game?***

### Collision Types
*Some collisions are always a disaster, some might be forced on us by an enemy, and some we actually want*

| We collide with...          | What we lose      | What the other side loses | Net             |
| --------------------------- | ----------------- | ------------------------- | --------------- |
| A teammate                  | two of our drones | nothing                   | pure loss       |
| An obstacle or the boundary | one of our drones | nothing                   | pure loss       |
| An enemy                    | one of our drones | one of theirs             | **an exchange** |

1. Teammate: hard constraint
	- Pure loss
	- Handled with cooperative GCBF
 2. Obstacle or boundary: hard constraint
	- Pure loss
3. Enemy, not engaged: robust constraint
	- "may be rammed"
	- **robust constraint:** safety rule must hold **even against the worst thing the enemy could do**
		- "tunable" set of enemy abilities
4. Enemy, engaged: interception goal
	- deliberate ramming
	- Interception objective (done by game layer)

$$
\text{constraints}_{i} = \{  \text{teammates}  \} \cup \{  \text{obstacles, boundary} \} \cup \{ \text{enemies not engaged} \}
$$
### Robust GCBF
*One difference: for enemies, require the rule to hold no matter what command the enemy sends, within a bounded set of possible commands*

Split ${}\dot{h}_{i}{}$ by who the neighbor is:
- Recall drone i's danger meter changes because its neighbors move: 
$$
\dot{h}_{i} = \sum_{j \in N_{i}} \frac{\partial h}{\partial x_{j}} \dot{x}_{j}
$$
- We can rewrite this into 3 kinds of neighbors: 
$$\dot h_i=\underbrace{\nabla_{x_i}h\,F(x_i,u_i)}_{\text{me}}+\underbrace{\sum_{j\in\mathcal N_i^{\text{team}}}\nabla_{x_j}h\,F(x_j,\pi_\phi)}_{\text{teammates: same policy}}+\underbrace{\sum_{k\in\mathcal N_i^{\text{opp}}}\nabla_{x_k}h\,\big(f(x_k)+g(x_k)d_k\big)}_{\text{opponents: unknown input }d_k}.$$
	- Me: We know the command ${}u_{i}{}$ (we choose it)
	- Teammates: We know the command (they run the shared policy ${}\pi_{\phi}{}$)
	- Opponents: We **don't** know their command (${}d_{k}{}$ is unknown)
		- 

Demand the rule for the worse case:
- Since ${}d_{k}{}$ unknown, assume the worst case from the allowed set ${}D{}$ (opponent capability set)
$$
\text{inf}_{d \in D} \dot{h}_{i} + \alpha(h_{i}) \geq 0
$$
	- *Pick the enemy command that hurts the most, and the rule still must pass*
		- "hurts the most" => pushes ${}h {}$ down the most

"Worst case" has a closed form:
- Take ${}D = \{ ||d_{k}||_{2} \leq \bar{d} \}{}$
	- Enemy can command anything up to size ${}\bar{d}{}$
$$\inf_{\|d_k\|\le\bar d}\nabla_{x_k}h\,\big(f(x_k)+g(x_k)d_k\big)=\nabla_{x_k}h\,f(x_k)-\bar d\,\big\|g(x_k)^{\!\top}\nabla_{x_k}h^{\!\top}\big\|_2.$$
		- Recall:
			- $\nabla_{x_k}h\,f(x_k)$: what the enemy does with no command (drift)
			- $\nabla_{x_k}h\,g(x_k)\,d_k$: the part the enemy steers with ${}d_{k}{}$
				- This is just a dot product: 
					- Let $w \;=\; g(x_k)^{\top}\nabla_{x_k}h^{\top}.$
						- *enemy's lever on my danger meter*
						- *points in the direction the enemy's command must go to raise my h the most*
					- Then $\nabla_{x_k}h\,g(x_k)\,d_k \;=\; w\cdot d_k.$
						- 
		- Now notice full strength is ${||d_{k}|| = \bar{d}}$
			- Therefore, $\inf_{\|d_k\|\le\bar d} w\cdot d_k \;=\; -\,\bar d\,\|w\|.$
		- ***Worst Case = what the enemy does by default minus (its max command size * how strongly its command can move my h)***

Skipping 5 steps (training details)



Skipping 5.4


### Cross-Layer Consistency: Treating Safety-Layer Deviation as a Disturbance
*The Guard-wins argument is a chain, each assumes the one before:*
1. one-on-on HJI (Guard i beats Striker j from here (${}w_{ij} =1{}$))
	- Assumes Guard ${}i{}$ actually flies that strategy
2. matching says: ${}\mu(s) \geq K_{G}{}$
	- Assumes Guards don't interfere
3. Conclusion: Guards win

*But with safety layer: two Guards heading to different Strikers can have crossing paths! Then teammate constraint makes the filter push them apart*.
=> *Can push a Guard out of its one-on-one dominance region*

#### 1. Deviation as disturbance
Assume the safety layer never moves the command by more than ${}\delta_{u}{}$: 
$$
||u_{safe} - u_{game}|| \leq \delta_{u}
$$
Then **shrink the control set** when solving the one-on-one HJI: 
$$
U\ \ominus\ B(\delta_u)=\{\,u:\ u+B(\delta_u)\subseteq U\,\}.
$$
- *Keep only the commands that still stay inside U, after a nudge of size ${}\delta_{u}{}$, in a ball (any direction)*
Therefore, the winning region computed with this smaller set remains valid after the safety layer acts.
*CONSERVATIVE! But guaranteed to be safe*

#### 2. Value margin
Just only count wins where $V\ \geq \varepsilon$, instead of ${}V > 0{}$.
- ${}\varepsilon{}$ is a **margin**
*A cheap heuristic!*

#### 3. Interference-aware assignment
Instead of tolerating the deviation, ***avoid causing it in the first place.***
Add a cost for crossing paths when doing the matching.
- Weighted matching
*Reduces deviations. But doesn't give any guarantees!*




## Opponent World Models and Intent Recognition
*We have so far assumed the opponent is either the worst-case (safety layer) or a perfect player (equilibrium).*
*But a real opponent is neither!*
***Can we learn who the opponent actually is, and quickly enough to use it?***
1. True capabilities
2. Current intent
3. Likely next actions




