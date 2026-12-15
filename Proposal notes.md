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
\dot{p=v}, \quad \dot{v}= u, \quad ||v||\leq v_{max}, \quad ||u|| \leq a_{max}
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
- 