
## Setup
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
