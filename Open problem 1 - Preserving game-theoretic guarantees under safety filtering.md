"incorporating safety layer deviation as a disturbance in the HJI so that the assignment layer’s guarantees survive safety-layer intervention (Section 5.5)"
### Setup
*One-on-one T0 reach-avoid game.*
- State: ${}x = (p_{S}, p_{G}){}$
- Dynamics (T0): each drone picks its own velocity: ${}u = \dot{p}{}$
- Control sets: each drone's command is limited by its top speed: 
$$
U_{S} = \{ ||u|| \leq v_{s} \}, \quad U_{G} = \{ ||u|| \leq v_{G} \}, \quad \rho= \frac{v_{G}}{v_{S}} < 1
$$
Guard wins: on time window ${}[0, T]{}$ if there is no time ${}\tau \leq T{}$ at which the Striker reaches the target, without having been stopped earlier.
- Stopped:
	- Guard rams: ${}||p_{S}- p_{G}|| \leq d_{c}{}$
	- Striker hits obstacles / leaves arena

### Two Layers
**Game layer**:
$$
u_{game} = \pi_{G}(x) \in U_{G}
$$
- "optimal move" from HJI

**Safety filter**:
$$
u_{safe} = \kappa(x, z, u_{game}) = \text{argmin}_{u \in U_{safe}(x, z)} ||u - u_{game}||^2
$$
- ${}z{}$: everything else the filter sees
- *send the safe command closest to the one you want*
	- ${}U_{safe} \subseteq U_{G}{}$: set of commands that pass every safety rule

### Deviation
Filter's correction: 
$$
d = u_{safe} - u_{game} \implies \text{ Guard actually flies} \quad \dot{p_{G}} = u_{game} + d
$$
- If ${}u_{game}{}$ already is in ${}U_{safe}{}$, then ${}d=0{}$

Ex:
- Guard at origin, teammate to left, so unit vector from teammate to me is ${}e = [1,0]{}$
- Rule is ${}e \cdot u \geq 0{}$ => ${}u_{x} \geq 0{}$ (don't move towards teammate, makes sense)
- Suppose now, the game layer wants ${}u_{game} = [-0.5, 0.2]{}$
	- This breaks the rule (${}u_{x} = -0.5 < 0{}$)
	- Therefore, filter projects onto halfplane => ${}u_{safe} = [0, 0.2]{}$
	- Deviation ${}d = [0.5, 0]{}$, size 0.5

***The pair game only sees x, but correction d depends on z (where teammate is) (WHY: d depends on u_safe, which depends on z). So two situations with the same x, but with different teammate positions give different d. => game can't predict d! So we treat it as an unknown disturbance.***

### Exact problem formulation: Deviation as a disturbance
*Plan with a smaller control set, and the win survives the safety layer*
Recall winning region: ${}\{ V > 0 \}{}$.
Now compute V with a smaller control set: 
$$
U_{G} \ominus B(\delta) = \{ u : u + B(\delta) \subseteq U_{G} \}
$$
- in T0: ball of radius ${}v_{G}-\delta{}$ (slower Guard)
The resulting winning region is (V computed with smaller set): 
$$
W_{\delta} = \{ V > 0 \}
$$
***Statement to be proved:***
$$
\forall x_{0} \in W_{\delta}: \exists \pi_{G}  \ \ \forall u_{S} \in U_{S} \ \  \forall d \text{ with} \ ||d(t)|| \leq \delta : \ \ \text{the Guard wins on [0,T]}
$$
=> *Start anywhere in the winning region computed with the "weaker" Guard. Then there exists a Guard strategy that wins, no matter how the Striker plays, no matter what nudges the safety layer applies, up to at most ${}\delta{}$*.

Also need to therefore prove: the real filter actually stays within ${}\delta{}$

### Idea: Merge deviation and Striker into one opponent
Since we can't predict ${}d{}$ (depends on where teammates are), it seems like a new kind of game

Notice the deviation is "against" the Guard.
Therefore, can regroup:
- Team Guard: picks ${}u_{game} \in U_G{}$
- Team Opponent: picks ${}u_{S}, d{}$
Now we have an ordinary two-player game! => can use HJI stuff




### Roadmap from here
1. Check literature
	- Read Fisac et al. (reach-avoid HJI theory), Chipade et al. (assignment + CBF filter), Choi et al. (robust control barrier value functions)
	- Figure out what is already proven
2. Build the actual winning Guard strategy
3. Figure out how to get ${}\delta$ (real filter needs to stay within it)
4. Test numerically
5. 