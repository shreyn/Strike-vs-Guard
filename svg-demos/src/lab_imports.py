"""Import the lab's pure-NumPy modules (no ROS needed) from external/AirStack."""
import sys
from pathlib import Path

_PKG = (Path(__file__).resolve().parents[1] / "external" / "AirStack" / "robot"
        / "ros_ws" / "src" / "svg_ground_control")
sys.path.insert(0, str(_PKG))

from svg_ground_control import cbf_filter, scenarios  # noqa: E402,F401
