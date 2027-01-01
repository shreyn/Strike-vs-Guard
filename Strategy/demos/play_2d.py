import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "2d"))  # so we can import sim.py
import sim
import play_value

FRAMES_PER_STEP = 10  # smooths the animation between the 0.5 s steps
starts = {"striker": np.array([5.0, 9.0]), "guard": np.array([6.0, 4.0])}
trails = {"striker": [], "guard": []}
dragging = None
frames = []
winner = ""

fig, ax = plt.subplots(figsize=(6, 6.5))
fig.subplots_adjust(bottom=0.15)
ax.set_xlim(0, sim.ARENA_SIZE)
ax.set_ylim(0, sim.ARENA_SIZE)
ax.set_aspect("equal")
ax.add_patch(plt.Circle(sim.TARGET_CENTER, sim.TARGET_RADIUS, color="green", alpha=0.25))
striker_dot, = ax.plot([], [], "o", color="coral", markersize=12, label="Striker")
guard_dot, = ax.plot([], [], "o", color="teal", markersize=12, label="Guard")
striker_trail, = ax.plot([], [], color="coral")
guard_trail, = ax.plot([], [], color="teal")
collision_circle = plt.Circle((0, 0), sim.COLLISION_DISTANCE, fill=False, color="teal", linestyle="--")
ax.add_patch(collision_circle)
ax.legend(loc="upper left")

def draw(striker, guard):
    striker_dot.set_data([striker[0]], [striker[1]])
    guard_dot.set_data([guard[0]], [guard[1]])
    collision_circle.center = (guard[0], guard[1])
    striker_trail.set_data([p[0] for p in trails["striker"]], [p[1] for p in trails["striker"]])
    guard_trail.set_data([p[0] for p in trails["guard"]], [p[1] for p in trails["guard"]])
    fig.canvas.draw_idle()

def reset():
    timer.stop()
    frames.clear()
    trails["striker"].clear()
    trails["guard"].clear()
    for name in starts:
        starts[name] = play_value.snap(starts[name])  # the table only knows grid points
    ax.set_title("V says: " + play_value.predicted_winner(starts["striker"], starts["guard"]) + " wins")
    draw(starts["striker"], starts["guard"])

def on_press(event):
    global dragging
    if event.inaxes != ax:
        return
    mouse = np.array([event.xdata, event.ydata])
    for name in starts:
        if np.linalg.norm(mouse - starts[name]) < 0.4:
            dragging = name

def on_motion(event):
    if dragging is None or event.inaxes != ax:
        return
    starts[dragging] = np.array([event.xdata, event.ydata])
    reset()

def on_release(event):
    global dragging
    dragging = None

def on_play(event):
    global winner
    reset()
    history = [(starts["striker"], starts["guard"])]
    winner = sim.play(starts["striker"], starts["guard"], play_value.striker_policy, play_value.guard_policy, play_value.TIME_STEP, history)
    for (striker, guard), (next_striker, next_guard) in zip(history[:-1], history[1:]):
        for fraction in np.linspace(0, 1, FRAMES_PER_STEP):
            frames.append((striker + fraction * (next_striker - striker), guard + fraction * (next_guard - guard)))
    timer.start()

def next_frame():
    if not frames:
        timer.stop()
        ax.set_title(winner + " wins")
        fig.canvas.draw_idle()
        return
    striker, guard = frames.pop(0)
    trails["striker"].append(striker)
    trails["guard"].append(guard)
    draw(striker, guard)

def on_reset(event):
    reset()

timer = fig.canvas.new_timer(interval=20)
timer.add_callback(next_frame)
play_button = Button(fig.add_axes([0.28, 0.03, 0.2, 0.06]), "Play")
play_button.on_clicked(on_play)
reset_button = Button(fig.add_axes([0.52, 0.03, 0.2, 0.06]), "Reset")
reset_button.on_clicked(on_reset)
fig.canvas.mpl_connect("button_press_event", on_press)
fig.canvas.mpl_connect("motion_notify_event", on_motion)
fig.canvas.mpl_connect("button_release_event", on_release)
reset()
plt.show()