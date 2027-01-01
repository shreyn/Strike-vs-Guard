# Strategy layer: who wins, and how should they move?

This folder starts with the smallest version of the game: one Striker against one Guard on a line. It is small enough
to solve exactly on a grid, so the answer can be checked against a simulation.

## The 1D game

| | |
|---|---|
| Arena | a line from 0 to 10 |
| Target | positions 0 to 2 |
| Speeds | Striker 1.0, Guard 0.5 (commanded velocity) |
| Collision | the drones come within 0.5 of each other |
| Striker wins | it reaches the target without colliding |
| Guard wins | they collide, the Striker leaves the arena, or the 30 s time limit runs out |

The Striker also wins if the Guard leaves the arena.

## Files

| File | What it does |
|---|---|
| [`src/1d/sim.py`](src/1d/sim.py) | The referee: moves both drones and decides the winner. On its own it runs simple scripted policies (Striker flies at the target, Guard flies at the Striker). |
| [`src/1d/value_function.py`](src/1d/value_function.py) | Computes the value function `V(striker, guard)` on a grid and plots who wins from every start. |
| [`src/1d/play_value.py`](src/1d/play_value.py) | Both drones pick moves by reading `V`, and the referee checks the winner against `V` from every grid start. |
| [`src/1d/plot_value.py`](src/1d/plot_value.py) | Plots `V` as a 3D surface with games drawn on it, and saves `value_moves.png`. |

## How `V` works

`V` is a table with one number for each pair of positions. `V <= 0` means the Striker wins from there, and `V > 0`
means the Guard wins. It is built by repeating this update until the table stops changing:

```
V_new(x) = max{ g(x), min{ l(x), min over Striker moves ( max over Guard replies V(x_next) ) } }
```

- `l(x)` is the target score: at most 0 when the Striker is in the target.
- `g(x)` is the collision score: above 0 when the drones have collided.
- Each drone can move left, stay, or move right on every step.

The grid spacing is 0.1 and the solver's time step is 0.2. The background is in the "Game-Theoretic Modeling" section
of [`Proposal notes.md`](../Proposal%20notes.md).

## Running it

Needs Python with `numpy` and `matplotlib`. Run from inside `src/1d`, because the plot is saved to the current folder.

```bash
cd Strategy/src/1d
python sim.py              # four test starts with the scripted policies
python value_function.py   # solve V, print the same four starts, save value.png
python play_value.py       # check the referee against V from every start
python plot_value.py       # 3D plot of V with games, save value_moves.png
```

## Results

![who wins from each starting position](src/1d/value.png)

- The solver stops changing after 38 sweeps.
- When both drones play from `V`, the referee agrees with `V` on all 10201 grid starts.

![V as a surface, with games played from it](src/1d/value_moves.png)

- Height is `V`. Each black line is one game played from `V`, shown from its start (dot) in the direction of the arrows.

## Limitations

- The Guard replies after seeing the Striker's move (`min` then `max`). This favors the Guard compared with moves that
  are truly simultaneous.
- The agreement check uses the same grid and time step as the solver, so it does not show how accurate `V` is between
  grid points or with smaller steps.
- `V` has no time limit and keeps both drones inside the arena, while the referee has a 30 s limit and boundaries.
