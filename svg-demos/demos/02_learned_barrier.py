"""Demo 2: what did the barrier network learn?

Train the network (src/train.py), then put drone 0 at the origin and slide
drone 1 around it. For each position of drone 1, record h of drone 0.

Left : h against distance, along several directions.
Right: h over the whole plane (drone 1's position relative to drone 0).
       Black line = where the network says h = 0 (its safe/unsafe boundary).
       Dashed circle = radius 2r (collision). Dotted circle = 2r + margin.
"""
import contextlib
import io
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from graph import build_graph      # noqa: E402
from train import train            # noqa: E402

R_SENSE, r, MARGIN = 2.0, 0.3, 0.2
CFG = dict(N=4, box=(0, 3, 0, 3), R=R_SENSE, r=r, margin=MARGIN)

random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
with contextlib.redirect_stdout(io.StringIO()):   # hide the training printout
    net = train(iters=3000, v_max=1.0, dt=0.02, alpha=1.0, **CFG)


def h_of_drone0(dx, dy):
    """h of drone 0 when drone 1 sits at (dx, dy) relative to it. No goals (zero arrow)."""
    p = np.array([[0.0, 0.0], [dx, dy]])
    g = build_graph(p, p.copy(), R_SENSE)
    with torch.no_grad():
        return net(g)[0, 0].item()


# ---- left panel: h against distance, several directions ----
d = np.linspace(0.05, 1.9, 80)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
for ang in np.linspace(0, 2 * np.pi, 8, endpoint=False):
    h = [h_of_drone0(x * np.cos(ang), x * np.sin(ang)) for x in d]
    ax1.plot(d, h, lw=1.2, alpha=0.8)
ax1.axhline(0, color="k", lw=0.8)
ax1.axvline(2 * r, color="C3", ls="--", label="2r (collision)")
ax1.axvline(2 * r + MARGIN, color="C3", ls=":", label="2r + margin")
ax1.set(xlabel="distance between the two drones", ylabel="h of drone 0",
        title="h vs distance (one line per direction)")
ax1.legend()

# ---- right panel: h over the plane ----
xs = np.linspace(-1.5, 1.5, 61)
H = np.array([[h_of_drone0(x, y) for x in xs] for y in xs])
lim = np.abs(H).max()
im = ax2.pcolormesh(xs, xs, H, cmap="RdBu", vmin=-lim, vmax=lim, shading="auto")
ax2.contour(xs, xs, H, levels=[0], colors="k", linewidths=2)
t = np.linspace(0, 2 * np.pi, 200)
ax2.plot(2 * r * np.cos(t), 2 * r * np.sin(t), "C3--", lw=1.2)
ax2.plot((2 * r + MARGIN) * np.cos(t), (2 * r + MARGIN) * np.sin(t), "C3:", lw=1.2)
ax2.plot(0, 0, "ko", ms=6)
ax2.set(aspect="equal", xlabel="drone 1 x (relative to drone 0)",
        ylabel="drone 1 y", title="h over the plane (black line: h = 0)")
fig.colorbar(im, ax=ax2, label="h  (blue = safe, red = unsafe)")
fig.tight_layout()

out = ROOT / "outputs"
out.mkdir(exist_ok=True)
fig.savefig(out / "02_learned_barrier.png", dpi=140)

# where does the learned boundary sit along the x axis?
hx = np.array([h_of_drone0(x, 0.0) for x in d])
cross = d[np.argmax(hx > 0)]
print(f"learned zero crossing along x: about {cross:.2f}   (collision at 2r = {2*r:.2f})")
