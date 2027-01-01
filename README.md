# Strike vs Guard: my notes and contributions

Personal notes and code for the **Strike vs Guard** research project.

![four controllers, same scene](GCBF/docs/04_four_controllers.gif)

## What is here

| | What it is |
|---|---|
| [`Proposal notes.md`](Proposal%20notes.md) | My notes on the project proposal, written in my own words: the fundamentals, the game setup, and GCBF / GCBF+. |
| [`GCBF/`](GCBF) | An implementation **from scratch** of a GCBF+-style safety layer: a learned control barrier function and a policy, both graph neural networks, for drone swarms in 2D. Runnable demos, figures and GIFs. Start with [`GCBF/README.md`](GCBF/README.md). |
| [`Strategy/`](Strategy) | The strategy layer, starting with one Striker against one Guard on a line: a simulator and an exact grid solution of who wins from every start. Start with [`Strategy/README.md`](Strategy/README.md). |
| [`Code notes.md`](Code%20notes.md) | Notes on the code I wrote: the graph, the data, the networks, and the training. |
| [`GCBF/NOTES.md`](GCBF/NOTES.md) | Technical notes on the implementation: how it works, results, what was tried and did not work, and gotchas. |

## The GCBF implementation at a glance

Drones fly to their goals without colliding. A learned barrier `h` says how safe each drone is, a "teacher" turns `h`
into the safe command closest to flying straight to the goal, and a small policy network learns to copy that teacher.

- As safe as the reference controller: collision-free in 92-100% of random scenes and 100% of "everyone meets in
  the middle" scenes (4 drones, 5 seeds).
- It reaches fewer goals than the reference on random scenes (48-61% vs 90%) because the learned barrier is a little
  over-cautious. This is described in [`GCBF/NOTES.md`](GCBF/NOTES.md).
- Small scale: 4 drones, 2D single-integrator dynamics, CPU only. The learned barrier has no safety guarantee.

## The 1D strategy game at a glance

A Striker tries to reach a target while a slower Guard tries to ram it. A value function computed on a grid says who
wins from each pair of starting positions, and both drones can read it to choose their moves.

![who wins from each starting position](Strategy/src/1d/value.png)

- When both drones play from the value function, the simulator agrees with it on all 10201 grid starts.
- Small scale: one drone per team on a line, and the Guard sees the Striker's move before replying. See
  [`Strategy/README.md`](Strategy/README.md).
