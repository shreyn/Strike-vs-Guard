# svg-demos

Small, runnable demos for the Strike vs Guard project. My own code lives in
`src/` and `demos/`; the lab's code is cloned unmodified into `external/`.

```
external/AirStack/   lab repo, branch yikuan/SVG_ground_control (not committed)
src/                 my reusable code (lab_imports.py wraps the lab's NumPy modules)
demos/               one script per demo
outputs/             scratch plots/GIFs from running demos (not committed)
docs/                finished figures shown below (committed)
```

Setup: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`
Re-clone external: `git clone --depth 1 --single-branch --branch yikuan/SVG_ground_control https://github.com/castacks/AirStack.git external/AirStack`


## Demo 1: head-on drones with the lab's CBF filter

![head-on demo](docs/01_head_on.gif)
![head-on plot](docs/01_head_on.png)
