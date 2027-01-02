# Original portions: MIT (see LICENSE-MIT).
# Unified/INT8 integration additions: GPL-3.0-only as part of the combined pack
# (see LICENSE and NOTICE).

"""GroovaMusic Producer custom node for ComfyUI.

The vendored ``groova`` package is the inference code from
https://github.com/inclusionAI/GroovaMusic (GroovaMusic Academic Research License),
adapted for split checkpoint/VAE folders, direct ABC input and ComfyUI progress.
"""

import os
import sys

_NODE_DIR = os.path.dirname(os.path.abspath(__file__))
if _NODE_DIR not in sys.path:
    sys.path.insert(0, _NODE_DIR)

from groova_nodes import comfy_entrypoint  # noqa: E402

WEB_DIRECTORY = "./web"

__all__ = ["comfy_entrypoint", "WEB_DIRECTORY"]
