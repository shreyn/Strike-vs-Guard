## High Level
Goal: find policies for both teams in a zero-sum reach-avoid game, where drones never crash by accident (safety), ram only on purpose, and take advantage of opponent's mistakes (exploitation).
## Assumptions
- 2D plane
- One striker, one guard
	- Striker's goal: touch target
	- Guard's goal: get close enough to striker ("tag" it)
- Target region is a circle
- Both drones identical (same max speed)
- No CBF for now

**Question: If both players play perfectly, for which starting positions does the striker win?**

## Definitions
1. Drone's position: ${}p = (x,y){}$
	- ${}p_{S}{}$: striker, ${}p_{G}{}$: guard
2. Distance: 
$$
||p_{S} - p_{G} || = \sqrt{ (x_{S}-x_{G})^2 + (y_{S}- y_{G})^2 }
$$
3. Target (circle):
	- Center: ${}c{}$, Radius: ${}r_{T}{}$
	- Point p is within target when distance is at most the radius: ${}||p-c|| \leq r_{T}{}$
4. Tag radius: ${}r_{tag}{}$
	- Striker tagged when: ${}||p_{S}-p_{G}|| \leq r_{tag}{}$
5. Valid starting states:
	- Striker outside target: ${}||p_{S} - c || > r_{T}{}$
	- Striker starts out of range of guards: ${}||p_{S}-p_{G}|| > r_{tag}{}$

**State**: ${}x= (p_{S}, p_{G}) = (x_{S}, y_{S}, x_{G}, y_{G}){}$

6. Velocity: ${}\dot{p} = \frac{dp}{dt} = \left( \frac{dx}{dt}, \frac{dy}{dt} \right){}$
7. Control: ${}u{}$
	- Choice is just velocity
	- ${}u_{S}{}$, ${}u_{G}{}$
8. Top speed: both have same top speed
	- ${}||u_{S}|| \leq v{}$, ${}||u_{G}|| \leq v{}$
9. Dynamics: single integrator: drone moves the exact way it commands
$$
\dot{p}_{S} = u_{S}, \quad \dot{p}_{G} = u_{G}
$$
**Winning and Losing:**
- Game ends when one happens:
	1. striker touches target
	2. guard tags striker
- For each event, inf is earliest time of that event happening:
$$
T_{reach} = \inf \{t \geq 0 : ||p_{S}(t) - c|| \leq r_{T}\}
$$
$$
T_{tag} = \inf \{t \geq 0 : ||p_{S}(t)-p_{G}(t) || \leq r_{tag}\}
$$
Therefore,
$$
\text{Striker wins} \iff T_{reach} < T_{tag}
$$

## Research Question
Let ${}Z{}$ be the set of all valid starting states, ${}z = (p_{S}, p_{G}) \in Z{}$. 
This can be partitioned into two parts: ${}Z = W_{S}\cup W_{G}{}$
1. ${}W_{S}{}$: striker-win region: striker can force a win, regardless of guard
2. ${}W_{G}{}$: guard-win region

## Strategies
Feedback: state as input, velocity as output
$$
u_{S} = \pi_{S}(z), \quad u_{G} = \pi_{G}(z)
$$
- Must obey speed cap ${}v{}$: 
$$
\forall z,\quad \|\pi_S(z)\| \leq v, \qquad \|\pi_G(z)\| \leq v \qquad
$$
Ex: striker just runs straight to target:
- unit vector from striker to ${}c{}$, times max speed ${}v{}$:
$$
\pi_{S}(z) = v \cdot \frac{c-p_{S}}{||c-p_{S}||}
$$
Dynamics:
$$
\dot{p_{S}} = \pi_{S}(z), \quad \dot{p_{G}}= \pi_{G}(z)
$$
- Given starting state ${}z_{0}{}$, this is an ODE

**Striker can force a win from ${}z_{0}{}$ when:**
$$
\exists \pi_{S} \quad \forall \pi_{G} : \quad T_{reach} < T_{tag}
$$
- there is some striker strategy that beats every possible guard strategy
Therefore:
$$
W_{S} = \{z_{0}\in Z : \exists \pi_{S} \forall \pi_{G} \quad T_{reach} < T_{tag}\}
$$
$$
W_{G} = Z \setminus W_{S}
$$
## Dominance Region
Computing ${}W_{S}{}$ directly means considering every strategy for both players. 
Instead, we ask: *If the striker flies straight to point p, and the guard tries to tag it there, who wins the race to p?*
- Set of points where the striker wins the race is called the dominance region

Striker's arrival time:
- Flies straight to p at max speed => distance / speed
$$
t_{S}(p) = \frac{||p-p_{S}||}{v}
$$
Guard's time:
- Guard doesn't need to reach p, it just needs to get within ${}r_{tag}{}$ of p.
$$
t_{G}(p) = \frac{||p-p_{G}||-r_{tag}}{v}
$$
We want:
$$
t_{S}(p) < t_{G}(p)
$$
$$
\Rightarrow ||p-p_{S}|| < ||p-p_{G}|| - r_{tag}
$$
$$
\Rightarrow ||p-p_{G}|| - ||p-p_{S}|| > r_{tag}
$$
- we want the point p to be closer to the stiker than to the guard by more than ${}r_{tag}{}$.

**Def: Dominance Region**: For a given state ${}z = (p_{S}, p_{G}){}$, 
$$
D_{S}(z) = \{ p\in \mathbb{R}^2 : ||p-p_{G}|| - ||p-p_{S}|| > r_{tag} \}
$$
#### Theorem
**If ${}p \in D_{S}(z){}$**, and the striker flies straight to p at max speed, then for ANY guard strategy, the distance between the drones stays above ${}r_{tag}{}$ for the whole trip.
