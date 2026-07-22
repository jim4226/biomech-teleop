"""ROS 2 nodes for biomech-teleop.

The nodes import the core estimators from the ``biomech_teleop`` package. That
package is standard-library only; install it once with ``pip install -e .`` from
the repository root so it is importable inside the colcon environment. As a
convenience for running straight from a source checkout, this shim also adds the
repo's ``python/`` directory to ``sys.path`` when the core is not already
importable.
"""

import os
import sys


def _ensure_core_importable() -> None:
    try:
        import biomech_teleop  # noqa: F401
        return
    except ImportError:
        pass
    # ros2/biomech_teleop_ros/biomech_teleop_ros/__init__.py -> repo root is 3 up
    here = os.path.dirname(os.path.abspath(__file__))
    core = os.path.normpath(os.path.join(here, "..", "..", "..", "python"))
    if os.path.isdir(os.path.join(core, "biomech_teleop")):
        sys.path.insert(0, core)


_ensure_core_importable()
