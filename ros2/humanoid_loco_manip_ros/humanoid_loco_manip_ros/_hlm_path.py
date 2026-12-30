"""Make the repo's `hlm` package importable from the installed ROS 2 package.

Set HLM_ROOT to the repository root (the launch file does this for you when
started from a source checkout).
"""
import os
import sys


def ensure_hlm():
    root = os.environ.get("HLM_ROOT")
    if root and root not in sys.path:
        sys.path.insert(0, root)
    try:
        import hlm  # noqa: F401
    except ImportError as e:  # pragma: no cover
        raise ImportError("cannot import 'hlm': export HLM_ROOT=/path/to/humanoid-loco-manip-demo") from e
