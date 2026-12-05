"""Active Viewpoint Selection (AVS) for face perception under specular glare.

Core modules here are simulator-independent: they never import Isaac Sim, so
data processing, training and policy inference run on any machine. The Isaac
Sim adapter lives in ``avs.envs.isaac_env`` and imports Isaac lazily.
"""

import os as _os
import sys as _sys

# Optional: extra site-packages directory for the Isaac Sim / InsightFace runtime.
if _os.environ.get("AVS_EXTRA_SITE"):
    _sys.path.insert(0, _os.environ["AVS_EXTRA_SITE"])

__version__ = "0.1.0"
